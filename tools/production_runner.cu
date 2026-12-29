#include "cuda_check.hpp"
#include "../native/depth_control_bridge.hpp"
#include "../native/history_bridge.hpp"
#include "../src/history_backpointer.hpp"
#include "../src/startup_footprint.hpp"
#include "../src/calibration_range.hpp"
#include "../src/native_layer_domain.hpp"
#include "../src/native_capacity.hpp"
#include "../src/state_identity.hpp"
#include "../src/cuda_locality.hpp"
#include "stream1_weight_io.hpp"
#include "production_score_mode.hpp"
#include "benchmark_frontier.hpp"
#include "goal_suffix.hpp"
#if defined(__linux__)
#include "pipeline_component_probe.cuh"
#endif
#include "../cuda/stream1_layout_inventory.hpp"
#include "../cuda/stream1_execution_contract.hpp"
#include "../cuda/stream1_execution_shape.hpp"
#include "../cuda/stream1_executor_contract.hpp"
#include "../cuda/stream1_transformer_chunk_launch.hpp"
#include "../cuda/stream1_transformer_policy_snapshot.hpp"
#include "host_memory_budget.hpp"
#include "history/host_admission.hpp"
#include "native_rank_status.hpp"
#include "../cuda/dispatcher.hpp"
#include "../cuda/final_materialize.hpp"
#include "../cuda/runtime_config.hpp"
#include "../cuda/stream3.hpp"
#include "../cuda/stream4.hpp"
#include "native_cuda_device.hpp"
#include "../src/hash.hpp"
#include "../src/owner_wire.hpp"
#include "../src/history_budget.hpp"
#include "../src/native_input.hpp"
#include "../src/state.hpp"
#include "../third_party/nlohmann/json.hpp"

#ifndef BEAM_HAS_LIBTORCH_STREAM1
#define BEAM_HAS_LIBTORCH_STREAM1 0
#endif

#if BEAM_HAS_LIBTORCH_STREAM1
#include "stream1_libtorch_ring_slot_launcher.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#if defined(__linux__)
#include <dlfcn.h>
#include <nccl.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <cstring>
#include <type_traits>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace beam;

#ifndef BEAM_ENABLE_DEPTH_LOGS
#define BEAM_ENABLE_DEPTH_LOGS 0
#endif

#ifndef BEAM_ENABLE_DEBUG_LOGS
#define BEAM_ENABLE_DEBUG_LOGS 0
#endif

#ifndef BEAM_DEBUG_STREAM_TIMING
#define BEAM_DEBUG_STREAM_TIMING 0
#endif

#ifndef BEAM_DEBUG_INFERENCE_TRACE
#define BEAM_DEBUG_INFERENCE_TRACE 0
#endif

#ifndef BEAM_DEBUG_PATH_TRACE
#define BEAM_DEBUG_PATH_TRACE 0
#endif

#ifndef BEAM_DEBUG_DEPTH_FLOW_TRACE
#define BEAM_DEBUG_DEPTH_FLOW_TRACE 0
#endif

namespace {

struct NativeEagerRingSlotLauncherState {
    StaticDeviceMemory* memory = nullptr;
    DispatcherDeviceTables tables{};
    const DispatcherNetwork* network = nullptr;
    Stream2SolvedBuffers solved{};
    RuntimeConfig config{};
    std::vector<cudaEvent_t> score_ready;
    std::vector<cudaEvent_t> hash_ready;

    ~NativeEagerRingSlotLauncherState() {
        destroy_events();
    }

    void reset_events(std::uint32_t inference_parallelism) {
        destroy_events();
        score_ready.assign(inference_parallelism, nullptr);
        hash_ready.assign(inference_parallelism, nullptr);
        for (std::uint32_t lane = 0; lane < inference_parallelism; ++lane) {
            BEAM_CUDA_CHECK(cudaEventCreateWithFlags(&score_ready[lane], cudaEventDisableTiming));
            BEAM_CUDA_CHECK(cudaEventCreateWithFlags(&hash_ready[lane], cudaEventDisableTiming));
        }
    }

    void destroy_events() noexcept {
        for (cudaEvent_t& event : score_ready) {
            if (event != nullptr) {
                cudaEventDestroy(event);
                event = nullptr;
            }
        }
        for (cudaEvent_t& event : hash_ready) {
            if (event != nullptr) {
                cudaEventDestroy(event);
                event = nullptr;
            }
        }
    }
};

void launch_native_eager_ring_slot(const DispatcherRingSlotLaunchContext& context, void* user) {
    if (user == nullptr) {
        throw std::invalid_argument("native_eager Stream1 launcher missing user pointer");
    }
    auto* state = static_cast<NativeEagerRingSlotLauncherState*>(user);
    if (state->memory == nullptr || state->network == nullptr) {
        throw std::invalid_argument("native_eager Stream1 launcher is not initialized");
    }
    if (context.lane >= state->config.inference_parallelism) {
        throw std::invalid_argument("native_eager Stream1 launcher lane exceeds inference_parallelism");
    }
    if (context.count > state->config.b_micro || context.b_micro != state->config.b_micro) {
        throw std::invalid_argument("native_eager Stream1 launcher b_micro/count mismatch");
    }

    StaticDeviceMemory& memory = *state->memory;
    const DispatcherNetwork& network = *state->network;
    const cudaEvent_t score_ready = state->score_ready.at(context.lane);
    const cudaEvent_t hash_ready = state->hash_ready.at(context.lane);
    const std::uint64_t candidates_per_slot =
        static_cast<std::uint64_t>(state->config.b_micro) * MOVE_COUNT;
    const std::uint64_t candidate_offset = context.candidate_offset;

    BEAM_CUDA_CHECK(cudaEventRecord(score_ready, context.stream1_lane));
    BEAM_CUDA_CHECK(cudaStreamWaitEvent(context.stream2_lane, score_ready, 0));
    if (network.uniform_score) {
        BEAM_CUDA_CHECK(cudaMemsetAsync(
            memory.streams.score_ring + candidate_offset,
            0,
            candidates_per_slot * sizeof(std::uint32_t),
            context.stream1_lane));
    } else if (network.backend == DispatcherStream1Backend::Mlp) {
        stream1_inference_cutlass_cuda(
            memory.current_frontier_states,
            memory.streams.parent_base + context.job,
            memory.streams.count + context.job,
            state->tables.generators,
            network.mlp_view,
            network.mlp_scratch_lanes.at(context.lane),
            memory.streams.score_ring + candidate_offset,
            state->config.b_micro,
            context.stream1_lane,
            memory.frontier_logical_to_physical);
    } else if (network.backend == DispatcherStream1Backend::PieceTransformer) {
        const std::uint32_t transformer_micro =
            network.transformer_micro == 0U ? state->config.b_micro : network.transformer_micro;
        launch_stream1_transformer_chunks_cuda(memory.current_frontier_states,
            memory.streams.parent_base + context.job, memory.streams.count + context.job,
            nullptr, false, network.transformer_view,
            network.transformer_scratch_lanes.at(context.lane),
            memory.streams.score_ring + candidate_offset, state->config.b_micro,
            transformer_micro, context.stream1_lane,
            Stream1NoChunkObserver{}, network.transformer_policy_snapshot,
            network.transformer_execution_contract, memory.frontier_logical_to_physical);
    } else {
        throw std::invalid_argument("unknown native_eager Stream1 dispatcher backend");
    }

    stream2_hash_goal_cuda(
        memory.current_frontier_states,
        memory.streams.parent_base + context.job,
        memory.streams.count + context.job,
        state->tables.generators,
        state->tables.central_state,
        state->tables.zobrist,
        memory.streams.hash_ring + candidate_offset,
        0,
        0,
        state->config.b_micro,
        0,
        state->config.local_rank,
        state->solved,
        context.stream2_lane,
        memory.frontier_logical_to_physical);
    BEAM_CUDA_CHECK(cudaEventRecord(hash_ready, context.stream2_lane));
    BEAM_CUDA_CHECK(cudaStreamWaitEvent(context.stream1_lane, hash_ready, 0));
}

using beam::input::parse_u64;

std::uint32_t env_u32(const char* name, std::uint32_t default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    const std::uint64_t parsed = parse_u64(value, name);
    if (parsed > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string("env value exceeds uint32: ") + name);
    }
    return static_cast<std::uint32_t>(parsed);
}

std::uint64_t env_u64(const char* name, std::uint64_t default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    return parse_u64(value, name);
}

bool env_present(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0';
}

std::uint32_t env_or_default_u32(const char* name, std::uint32_t default_value) {
    return env_present(name) ? env_u32(name, default_value) : default_value;
}

bool env_bool(const char* name, bool default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    return std::strcmp(value, "1") == 0 ||
        std::strcmp(value, "true") == 0 ||
        std::strcmp(value, "TRUE") == 0 ||
        std::strcmp(value, "on") == 0 ||
        std::strcmp(value, "ON") == 0;
}

bool folded_projection_for_rank(std::uint32_t rank, std::uint32_t world, std::uint32_t parents) {
    // Only low-level A/B tools pin this override. The public adapter passes
    // an ordered vector of measured choices for the admitted parent batch.
    if (env_present("BEAM_STREAM1_PACK_FOLDED_ROWS")) {
        return env_bool("BEAM_STREAM1_PACK_FOLDED_ROWS", false);
    }
    const char* raw = std::getenv("BEAM_STREAM1_FOLDED_PROFILE");
    if (raw == nullptr) return false;
    const std::string profile(raw);
    const auto sep = profile.find(':');
    if (sep == std::string::npos || sep == 0 ||
        profile.find_first_not_of("0123456789") != sep ||
        profile.size() - sep - 1 != world || rank >= world ||
        profile.find_first_not_of("01", sep + 1) != std::string::npos) {
        throw std::runtime_error("invalid folded projection profile");
    }
    // A changed outer geometry has no paired result for this launch.
    return profile.substr(0, sep) == std::to_string(parents) && profile[sep + 1 + rank] == '1';
}

std::filesystem::path env_path(const char* name, const char* default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return std::filesystem::path(default_value);
    }
    return std::filesystem::path(value);
}

std::filesystem::path required_env_path(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        throw std::runtime_error(std::string("required environment path is missing: ") + name);
    }
    return std::filesystem::path(value);
}

struct PredictStatsConfig {
    std::uint32_t verbose = 0;
    std::filesystem::path jsonl_path;
    std::uint32_t rank = 0;
    std::uint32_t device_local_rank = 0;
};

struct PredictStatsSummary {
    std::uint64_t count = 0;
    std::uint32_t min_key = 0;
    std::uint32_t p01_key = 0;
    std::uint32_t p05_key = 0;
    std::uint32_t p50_key = 0;
    std::uint32_t p95_key = 0;
    std::uint32_t p99_key = 0;
    std::uint32_t max_key = 0;
    double mean_key = 0.0;
};

PredictStatsConfig predict_stats_config_from_env(std::uint32_t rank, std::uint32_t cuda_ordinal) {
    PredictStatsConfig config{};
    config.verbose = env_u32("BEAM_PREDICT_STATS_VERBOSE", 0);
    config.jsonl_path = env_path("BEAM_PREDICT_STATS_PATH", "");
    config.rank = rank;
    config.device_local_rank = cuda_ordinal;
    if (!config.jsonl_path.empty()) {
        config.jsonl_path += ".rank" + std::to_string(config.rank) + ".jsonl";
    }
    return config;
}

double score_key_to_score(std::uint32_t key) {
    return static_cast<double>(key) / static_cast<double>(SCORE_SCALE);
}

double score_key_to_score(double key) {
    return key / static_cast<double>(SCORE_SCALE);
}

std::uint32_t percentile_from_hist(
    const std::vector<std::uint64_t>& hist,
    std::uint64_t count,
    std::uint32_t percentile) {
    if (count == 0U) {
        return 0;
    }
    const std::uint64_t target =
        (count * static_cast<std::uint64_t>(percentile) + 99ULL) / 100ULL;
    std::uint64_t cumulative = 0;
    for (std::uint32_t score = 0; score < hist.size(); ++score) {
        cumulative += hist[score];
        if (cumulative >= std::max<std::uint64_t>(target, 1ULL)) {
            return score;
        }
    }
    return static_cast<std::uint32_t>(hist.size() - 1U);
}

PredictStatsSummary summarize_score_hist(const std::vector<std::uint64_t>& hist) {
    PredictStatsSummary summary{};
    long double weighted_sum = 0.0L;
    bool seen = false;
    for (std::uint32_t score = 0; score < hist.size(); ++score) {
        const std::uint64_t value = hist[score];
        if (value == 0U) {
            continue;
        }
        if (!seen) {
            summary.min_key = score;
            seen = true;
        }
        summary.max_key = score;
        summary.count += value;
        weighted_sum += static_cast<long double>(score) * static_cast<long double>(value);
    }
    if (summary.count == 0U) {
        return summary;
    }
    summary.mean_key = static_cast<double>(weighted_sum / static_cast<long double>(summary.count));
    summary.p01_key = percentile_from_hist(hist, summary.count, 1);
    summary.p05_key = percentile_from_hist(hist, summary.count, 5);
    summary.p50_key = percentile_from_hist(hist, summary.count, 50);
    summary.p95_key = percentile_from_hist(hist, summary.count, 95);
    summary.p99_key = percentile_from_hist(hist, summary.count, 99);
    return summary;
}

PredictStatsSummary summarize_frontier_scores(
    const CandidateMeta* candidates,
    std::uint32_t count) {
    PredictStatsSummary summary{};
    if (candidates == nullptr || count == 0U) {
        return summary;
    }
    std::vector<std::uint64_t> hist(SCORE_BIN_COUNT);
    std::uint64_t overflow = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t score = candidates[i].score_key;
        if (score < SCORE_BIN_COUNT) {
            ++hist[score];
        } else {
            ++overflow;
        }
    }
    summary = summarize_score_hist(hist);
    summary.count += overflow;
    return summary;
}

void write_predict_stats_jsonl(
    const std::filesystem::path& path,
    std::uint32_t depth,
    const PredictStatsSummary& score,
    const PredictStatsSummary& frontier,
    std::uint32_t threshold,
    std::uint32_t final_candidate_count,
    std::uint64_t generated_candidates,
    std::uint32_t rank = 0,
    std::uint32_t device_local_rank = 0) {
    if (path.empty()) {
        return;
    }
    std::ofstream out(path, std::ios::app);
    if (!out) {
        throw std::runtime_error("cannot open BEAM_PREDICT_STATS_PATH for append: " + path.string());
    }
    out << std::setprecision(10)
        << "{\"rank\":" << rank
        << ",\"device_local_rank\":" << device_local_rank
        << ",\"depth\":" << depth
        << ",\"generated_count\":" << generated_candidates
        << ",\"hist_count\":" << score.count
        << ",\"score_min\":" << score_key_to_score(score.min_key)
        << ",\"score_p01\":" << score_key_to_score(score.p01_key)
        << ",\"score_p05\":" << score_key_to_score(score.p05_key)
        << ",\"score_mean\":" << score_key_to_score(score.mean_key)
        << ",\"score_p50\":" << score_key_to_score(score.p50_key)
        << ",\"score_p95\":" << score_key_to_score(score.p95_key)
        << ",\"score_p99\":" << score_key_to_score(score.p99_key)
        << ",\"score_max\":" << score_key_to_score(score.max_key)
        << ",\"best_frontier_min\":" << score_key_to_score(frontier.min_key)
        << ",\"best_frontier_mean\":" << score_key_to_score(frontier.mean_key)
        << ",\"frontier_p50\":" << score_key_to_score(frontier.p50_key)
        << ",\"frontier_p99\":" << score_key_to_score(frontier.p99_key)
        << ",\"threshold\":" << score_key_to_score(threshold)
        << ",\"final_candidate_count\":" << final_candidate_count
        << "}\n";
    out.flush();
    if (!out) {
        throw std::runtime_error("cannot write prediction stats: " + path.string());
    }
}

void emit_predict_record(const std::string& record) {
#if defined(__linux__)
    // One bounded write preserves record framing across processes sharing a pipe.
    const long observed = ::fpathconf(STDOUT_FILENO, _PC_PIPE_BUF);
    const std::size_t limit = observed > 0 ? static_cast<std::size_t>(observed) : 512U;
    if (record.empty() || record.size() > limit || record.back() != '\n') {
        throw std::runtime_error("prediction record exceeds atomic stdout limit");
    }
    std::cout.flush();
    ssize_t written;
    do {
        written = ::write(STDOUT_FILENO, record.data(), record.size());
    } while (written < 0 && errno == EINTR);
    if (written < 0 || static_cast<std::size_t>(written) != record.size()) {
        throw std::runtime_error("failed atomic prediction record write");
    }
#else
    std::cout << record;
    if (!std::cout) {
        throw std::runtime_error("failed prediction record write");
    }
#endif
}

void log_predict_stats(
    const PredictStatsConfig& config,
    std::uint32_t depth,
    const std::vector<std::uint64_t>& score_hist,
    const CandidateMeta* final_candidates,
    const FinalizeDepthState& final_state,
    std::uint64_t generated_candidates) {
    if (config.verbose == 0U) {
        return;
    }
    const PredictStatsSummary score = summarize_score_hist(score_hist);
    const PredictStatsSummary frontier =
        summarize_frontier_scores(final_candidates, final_state.final_candidate_count);
    // Assemble privately: individual field insertions can interleave across ranks.
    std::ostringstream record;
    record << std::setprecision(6)
              << "predict_stats"
              << " depth=" << depth
              << " generated_count=" << generated_candidates
              << " hist_count=" << score.count
              << " score_min=" << score_key_to_score(score.min_key)
              << " score_p01=" << score_key_to_score(score.p01_key)
              << " score_p05=" << score_key_to_score(score.p05_key)
              << " score_mean=" << score_key_to_score(score.mean_key)
              << " score_p50=" << score_key_to_score(score.p50_key)
              << " score_p95=" << score_key_to_score(score.p95_key)
              << " score_p99=" << score_key_to_score(score.p99_key)
              << " score_max=" << score_key_to_score(score.max_key)
              << " best_frontier_min=" << score_key_to_score(frontier.min_key)
              << " best_frontier_mean=" << score_key_to_score(frontier.mean_key)
              << " threshold=" << score_key_to_score(final_state.final_threshold)
              << "\n";
    emit_predict_record(record.str());
    if (config.verbose >= 10U) {
        std::ostringstream detail;
        detail << "predict_stats_detail"
                  << " depth=" << depth
                  << " frontier_p01=" << score_key_to_score(frontier.p01_key)
                  << " frontier_p05=" << score_key_to_score(frontier.p05_key)
                  << " frontier_p50=" << score_key_to_score(frontier.p50_key)
                  << " frontier_p95=" << score_key_to_score(frontier.p95_key)
                  << " frontier_p99=" << score_key_to_score(frontier.p99_key)
                  << " frontier_max=" << score_key_to_score(frontier.max_key)
                  << " selected_ratio="
                  << (generated_candidates == 0U
                          ? 0.0
                          : static_cast<double>(final_state.final_candidate_count) /
                                static_cast<double>(generated_candidates))
                  << "\n";
        emit_predict_record(detail.str());
    }
    write_predict_stats_jsonl(
        config.jsonl_path,
        depth,
        score,
        frontier,
        final_state.final_threshold,
        final_state.final_candidate_count,
        generated_candidates,
        config.rank,
        config.device_local_rank);
}

std::uint32_t parse_next_u32(const std::string& text, std::size_t& pos, const char* context) {
    while (pos < text.size() && (text[pos] < '0' || text[pos] > '9')) {
        ++pos;
    }
    if (pos >= text.size()) {
        throw std::runtime_error(std::string("missing integer in ") + context);
    }
    std::uint64_t value = 0;
    while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
        value = value * 10ULL + static_cast<std::uint64_t>(text[pos] - '0');
        if (value > std::numeric_limits<std::uint8_t>::max()) {
            throw std::runtime_error(std::string("integer out of uint8 range in ") + context);
        }
        ++pos;
    }
    return static_cast<std::uint32_t>(value);
}

using beam::input::read_text_file;

using beam::input::load_p900_moves;

using beam::input::load_central_state;

using beam::input::load_initial_state_from_test_csv;

using beam::input::parse_state_text;

bool load_state_override(const char* text_env, const char* file_env, State128& out, const char* context) {
    if (const char* state_text = std::getenv(text_env)) {
        if (state_text[0] != '\0') {
            out = parse_state_text(state_text, context);
            return true;
        }
    }
    if (const char* state_file = std::getenv(file_env)) {
        if (state_file[0] != '\0') {
            out = parse_state_text(read_text_file(state_file), context);
            return true;
        }
    }
    return false;
}

std::string timestamp_id() {
    const auto now = std::chrono::system_clock::now();
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
    return std::to_string(seconds);
}

std::filesystem::path make_history_dir(
    std::uint64_t puzzle_id,
    std::uint32_t depth_limit,
    std::uint64_t beam,
    std::uint32_t rank,
    std::uint32_t world_size) {
    if (env_present("BEAM_HISTORY_DIR")) {
        std::filesystem::path dir = env_path("BEAM_HISTORY_DIR", "");
        if (world_size > 1U) {
            dir /= "rank-" + std::to_string(rank);
        }
        std::filesystem::create_directories(dir);
        return dir;
    }
    std::filesystem::path dir = "test_results";
    std::string name = "candidate_history_p" + std::to_string(puzzle_id) +
        "_d" + std::to_string(depth_limit) +
        "_b" + std::to_string(beam);
    if (world_size > 1U) {
        name += "_r" + std::to_string(rank);
    }
    name += "_" + timestamp_id();
    dir /= name;
    std::filesystem::create_directories(dir);
    return dir;
}

std::string state_to_text(const State128& state) {
    std::ostringstream out;
    for (std::uint32_t i = 0; i < STATE_LEN; ++i) {
        if (i != 0U) {
            out << ',';
        }
        out << static_cast<std::uint32_t>(state.v[i]);
    }
    return out.str();
}

std::string submit_move_name(const std::string& raw_name) {
    if (!raw_name.empty() && raw_name.back() == '\'') {
        return "-" + raw_name.substr(0, raw_name.size() - 1U);
    }
    return raw_name;
}

std::string moves_to_path_text(const std::vector<std::uint8_t>& moves, const std::vector<std::string>& names) {
    std::ostringstream out;
    for (std::size_t i = 0; i < moves.size(); ++i) {
        if (i != 0U) {
            out << '.';
        }
        const std::uint32_t move = moves[i];
        if (move >= names.size()) {
            throw std::runtime_error("solution move index exceeds names table");
        }
        out << submit_move_name(names[move]);
    }
    return out.str();
}

std::vector<std::uint8_t> parse_solution_path_text(
    const std::string& path_text,
    const std::vector<std::string>& names) {
    std::unordered_map<std::string, std::uint8_t> move_by_name;
    for (std::uint32_t move = 0; move < names.size(); ++move) {
        move_by_name.emplace(submit_move_name(names[move]), static_cast<std::uint8_t>(move));
    }
    std::vector<std::uint8_t> moves;
    std::size_t begin = 0;
    while (begin <= path_text.size()) {
        const std::size_t end = path_text.find('.', begin);
        const std::string token = path_text.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
        const auto found = move_by_name.find(token);
        if (found == move_by_name.end()) {
            throw std::runtime_error("tracked solution path contains unknown move token: " + token);
        }
        moves.push_back(found->second);
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1U;
    }
    return moves;
}

std::vector<std::string> split_csv_line_simple(const std::string& line) {
    std::vector<std::string> fields;
    std::string current;
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (ch == '"') {
            if (quoted && i + 1U < line.size() && line[i + 1U] == '"') {
                current.push_back('"');
                ++i;
            } else {
                quoted = !quoted;
            }
        } else if (ch == ',' && !quoted) {
            fields.push_back(current);
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    fields.push_back(current);
    return fields;
}

std::string trim_ascii(std::string text) {
    while (!text.empty() && (text.back() == '\r' || text.back() == '\n' || text.back() == ' ' || text.back() == '\t')) {
        text.pop_back();
    }
    std::size_t begin = 0;
    while (begin < text.size() && (text[begin] == ' ' || text[begin] == '\t')) {
        ++begin;
    }
    if (begin != 0U) {
        text.erase(0, begin);
    }
    return text;
}

std::string parse_json_string_at(const std::string& text, std::size_t& pos, const char* context) {
    if (pos >= text.size() || text[pos] != '"') {
        throw std::runtime_error(std::string("expected JSON string: ") + context);
    }
    ++pos;
    std::string out;
    while (pos < text.size()) {
        const char ch = text[pos++];
        if (ch == '"') {
            return out;
        }
        if (ch == '\\') {
            if (pos >= text.size()) {
                throw std::runtime_error(std::string("unterminated JSON escape: ") + context);
            }
            const char escaped = text[pos++];
            if (escaped == '"' || escaped == '\\' || escaped == '/') {
                out.push_back(escaped);
            } else if (escaped == 'n') {
                out.push_back('\n');
            } else if (escaped == 'r') {
                out.push_back('\r');
            } else if (escaped == 't') {
                out.push_back('\t');
            } else {
                throw std::runtime_error(std::string("unsupported JSON escape in ") + context);
            }
        } else {
            out.push_back(ch);
        }
    }
    throw std::runtime_error(std::string("unterminated JSON string: ") + context);
}

void skip_json_ws(const std::string& text, std::size_t& pos) {
    while (pos < text.size() &&
           (text[pos] == ' ' || text[pos] == '\n' || text[pos] == '\r' || text[pos] == '\t')) {
        ++pos;
    }
}

using beam::input::load_initial_states_from_test_csv;

struct RepairTask {
    std::uint64_t repair_id = 0;
    std::uint64_t solution_job_id = 0;
    std::uint64_t puzzle_id = 0;
    std::uint32_t solution_index = 0;
    std::uint32_t depth_limit = 0;
    std::uint32_t window = 0;
    std::uint32_t start_step = 0;
    std::uint32_t target_step = 0;
    std::uint32_t old_segment_len = 0;
    std::uint32_t original_length = 0;
    State128 start_state{};
    State128 target_state{};
    std::string prefix_path;
    std::string old_segment_path;
    std::string suffix_path;
    std::string original_path;
};

struct RepairSolutionAssembly {
    std::uint64_t solution_job_id = 0;
    std::uint64_t puzzle_id = 0;
    std::uint32_t solution_index = 0;
    std::uint32_t original_length = 0;
    std::string original_path;
    std::vector<RepairTask> tasks;
};

State128 apply_move_flat_host(
    const State128& parent,
    const std::vector<std::uint8_t>& generators,
    std::uint8_t move);

std::vector<State128> states_along_solution(
    const State128& initial,
    const std::vector<std::uint8_t>& moves,
    const std::vector<std::uint8_t>& generators) {
    std::vector<State128> states;
    states.reserve(moves.size() + 1U);
    states.push_back(initial);
    for (std::uint8_t move : moves) {
        states.push_back(apply_move_flat_host(states.back(), generators, move));
    }
    return states;
}

std::vector<RepairSolutionAssembly> build_repair_solutions_from_csv(
    const std::filesystem::path& solutions_csv,
    const std::map<std::uint64_t, State128>& initial_states,
    const std::vector<std::uint8_t>& generators,
    const std::vector<std::string>& move_names,
    std::uint32_t k1_radius,
    std::uint32_t search_depth,
    std::uint64_t first_solution_index,
    std::uint64_t max_solutions) {
    std::ifstream file(solutions_csv);
    if (!file) {
        throw std::runtime_error("cannot open repair solutions csv: " + solutions_csv.string());
    }
    const std::uint32_t window = k1_radius + search_depth;
    if (window == 0U) {
        throw std::runtime_error("repair window must be nonzero");
    }
    const std::string file_text(
        (std::istreambuf_iterator<char>(file)),
        std::istreambuf_iterator<char>());
    if (file_text.empty()) {
        throw std::runtime_error("repair solutions csv is empty: " + solutions_csv.string());
    }
    std::vector<std::pair<std::uint64_t, std::string>> solution_rows;
    std::size_t format_probe = 0;
    skip_json_ws(file_text, format_probe);
    if (format_probe < file_text.size() && file_text[format_probe] == '{') {
        std::size_t pos = format_probe + 1U;
        while (true) {
            skip_json_ws(file_text, pos);
            if (pos >= file_text.size()) {
                throw std::runtime_error("unterminated repair solutions JSON object");
            }
            if (file_text[pos] == '}') {
                break;
            }
            const std::string key = parse_json_string_at(file_text, pos, "repair puzzle_id");
            const std::uint64_t puzzle_id = parse_u64(trim_ascii(key).c_str(), "repair puzzle_id");
            skip_json_ws(file_text, pos);
            if (pos >= file_text.size() || file_text[pos++] != ':') {
                throw std::runtime_error("expected ':' after repair JSON puzzle id");
            }
            skip_json_ws(file_text, pos);
            if (pos >= file_text.size() || file_text[pos++] != '[') {
                throw std::runtime_error("expected solution array in repair JSON");
            }
            while (true) {
                skip_json_ws(file_text, pos);
                if (pos >= file_text.size()) {
                    throw std::runtime_error("unterminated repair JSON solution array");
                }
                if (file_text[pos] == ']') {
                    ++pos;
                    break;
                }
                solution_rows.emplace_back(puzzle_id, parse_json_string_at(file_text, pos, "repair solution path"));
                skip_json_ws(file_text, pos);
                if (pos < file_text.size() && file_text[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < file_text.size() && file_text[pos] == ']') {
                    continue;
                }
                throw std::runtime_error("expected ',' or ']' in repair JSON solution array");
            }
            skip_json_ws(file_text, pos);
            if (pos < file_text.size() && file_text[pos] == ',') {
                ++pos;
            }
        }
    } else {
        std::istringstream input(file_text);
        std::string header;
        if (!std::getline(input, header)) {
            throw std::runtime_error("repair solutions csv is empty: " + solutions_csv.string());
        }
        const std::vector<std::string> names = split_csv_line_simple(header);
        std::size_t id_col = 0;
        std::size_t path_col = names.empty() ? 1U : names.size() - 1U;
        for (std::size_t i = 0; i < names.size(); ++i) {
            const std::string name = trim_ascii(names[i]);
            if (name == "initial_state_id" || name == "id" || name == "puzzle_id") {
                id_col = i;
            } else if (name == "path" || name == "solution") {
                path_col = i;
            }
        }
        std::string line;
        while (std::getline(input, line)) {
            if (line.empty()) {
                continue;
            }
            const std::vector<std::string> fields = split_csv_line_simple(line);
            if (fields.size() <= std::max(id_col, path_col)) {
                continue;
            }
            solution_rows.emplace_back(
                parse_u64(trim_ascii(fields[id_col]).c_str(), "repair puzzle_id"),
                trim_ascii(fields[path_col]));
        }
    }
    std::stable_sort(
        solution_rows.begin(),
        solution_rows.end(),
        [](const auto& a, const auto& b) {
            return a.first > b.first;
        });

    std::vector<RepairSolutionAssembly> out;
    std::uint64_t seen_solution_rows = 0;
    std::uint64_t solution_job_id = 9'200'000ULL;
    std::uint64_t repair_id = 9'100'000ULL;
    for (const auto& solution_row : solution_rows) {
        if (seen_solution_rows++ < first_solution_index) {
            continue;
        }
        if (max_solutions != 0ULL && out.size() >= max_solutions) {
            break;
        }
        const std::uint64_t puzzle_id = solution_row.first;
        const std::string original_path = trim_ascii(solution_row.second);
        if (original_path.empty()) {
            continue;
        }
        const auto initial_found = initial_states.find(puzzle_id);
        if (initial_found == initial_states.end()) {
            throw std::runtime_error("repair puzzle_id not found in test csv: " + std::to_string(puzzle_id));
        }
        const std::vector<std::uint8_t> moves = parse_solution_path_text(original_path, move_names);
        if (moves.empty()) {
            continue;
        }
        const std::vector<State128> states = states_along_solution(initial_found->second, moves, generators);
        RepairSolutionAssembly assembly;
        assembly.solution_job_id = ++solution_job_id;
        assembly.puzzle_id = puzzle_id;
        assembly.solution_index = 0;
        assembly.original_length = static_cast<std::uint32_t>(moves.size());
        assembly.original_path = original_path;
        std::uint32_t start_step = 0;
        while (start_step < moves.size()) {
            const std::uint32_t target_step =
                std::min<std::uint32_t>(static_cast<std::uint32_t>(moves.size()), start_step + window);
            RepairTask task;
            task.repair_id = ++repair_id;
            task.solution_job_id = assembly.solution_job_id;
            task.puzzle_id = puzzle_id;
            task.solution_index = assembly.solution_index;
            task.depth_limit = search_depth;
            task.window = window;
            task.start_step = start_step;
            task.target_step = target_step;
            task.old_segment_len = target_step - start_step;
            task.original_length = assembly.original_length;
            task.start_state = states[start_step];
            task.target_state = states[target_step];
            task.original_path = original_path;
            task.prefix_path = moves_to_path_text(
                std::vector<std::uint8_t>(moves.begin(), moves.begin() + start_step),
                move_names);
            task.old_segment_path = moves_to_path_text(
                std::vector<std::uint8_t>(moves.begin() + start_step, moves.begin() + target_step),
                move_names);
            task.suffix_path = moves_to_path_text(
                std::vector<std::uint8_t>(moves.begin() + target_step, moves.end()),
                move_names);
            assembly.tasks.push_back(std::move(task));
            start_step = target_step;
        }
        out.push_back(std::move(assembly));
    }
    return out;
}

State128 apply_move_flat_host(const State128& parent, const std::vector<std::uint8_t>& generators, std::uint8_t move) {
    if (move >= MOVE_COUNT) {
        throw std::runtime_error("solution move exceeds MOVE_COUNT");
    }
    State128 child{};
    const std::uint64_t base = static_cast<std::uint64_t>(move) * STATE_STORAGE_LEN;
    for (std::uint32_t p = 0; p < STATE_STORAGE_LEN; ++p) {
        child.v[p] = parent.v[generators[base + p]];
    }
    clear_state_padding(child);
    return child;
}

bool states_equal_storage(const State128& a, const State128& b) {
    for (std::uint32_t p = 0; p < STATE_STORAGE_LEN; ++p) {
        if (a.v[p] != b.v[p]) {
            return false;
        }
    }
    return true;
}

struct Hash128Hasher {
    std::size_t operator()(Hash128 hash) const noexcept {
        return static_cast<std::size_t>(hash128_distribution_key(hash, 0x7f4a7c159e3779b9ULL));
    }
};

struct PackedSuffix {
    std::uint64_t moves = 0;
    std::uint8_t len = 0;
};

// The CUDA suffix reader extracts five bits per move in little-endian order.
constexpr std::uint32_t suffix_move_bits = 5U;
constexpr std::uint32_t suffix_move_count_limit = 1U << suffix_move_bits;
constexpr std::uint32_t suffix_length_limit =
    std::numeric_limits<std::uint64_t>::digits / suffix_move_bits;

struct SuffixCapacityError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct SolvedNeighborhoodCollision : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void validate_suffix_radius(std::uint32_t radius) {
    if (radius > suffix_length_limit || MOVE_COUNT > suffix_move_count_limit)
        throw SuffixCapacityError("suffix radius or move alphabet exceeds the packed move format");
}

void validate_suffix_generators(const std::vector<std::uint8_t>& generators) {
    if (STATE_STORAGE_LEN > std::numeric_limits<std::uint8_t>::max() + 1U ||
        generators.size() != MOVE_COUNT * STATE_STORAGE_LEN)
        throw std::invalid_argument("suffix lookup requires byte-indexed padded generators");
}

State128 apply_inverse_move_flat_host(
    const State128& child,
    const std::vector<std::uint8_t>& generators,
    std::uint8_t move) {
    if (move >= MOVE_COUNT) {
        throw std::runtime_error("inverse move exceeds MOVE_COUNT");
    }
    State128 parent{};
    const std::uint64_t base = static_cast<std::uint64_t>(move) * STATE_STORAGE_LEN;
    for (std::uint32_t p = 0; p < STATE_STORAGE_LEN; ++p) {
        parent.v[generators[base + p]] = child.v[p];
    }
    clear_state_padding(parent);
    return parent;
}

void require_suffix_extension(PackedSuffix suffix, std::uint8_t move) {
    if (move >= MOVE_COUNT || move >= suffix_move_count_limit || suffix.len >= suffix_length_limit)
        throw SuffixCapacityError("move or length exceeds the packed suffix format");
}

PackedSuffix prepend_suffix_move(PackedSuffix suffix, std::uint8_t move) {
    require_suffix_extension(suffix, move);
    suffix.moves = (suffix.moves << suffix_move_bits) | static_cast<std::uint64_t>(move);
    ++suffix.len;
    return suffix;
}

PackedSuffix append_suffix_move(PackedSuffix suffix, std::uint8_t move) {
    require_suffix_extension(suffix, move);
    suffix.moves |= static_cast<std::uint64_t>(move) << (suffix_move_bits * suffix.len);
    ++suffix.len;
    return suffix;
}

std::uint8_t packed_suffix_move_host(PackedSuffix suffix, std::uint32_t index) {
    if (index >= suffix.len || suffix.len > suffix_length_limit)
        throw std::out_of_range("packed suffix move index exceeds its length");
    return static_cast<std::uint8_t>(
        (suffix.moves >> (suffix_move_bits * index)) & (suffix_move_count_limit - 1U));
}

void append_packed_suffix(std::vector<std::uint8_t>& moves, PackedSuffix suffix) {
    for (std::uint32_t i = 0; i < suffix.len; ++i) {
        moves.push_back(packed_suffix_move_host(suffix, i));
    }
}

std::uint64_t next_power_of_two_u64(std::uint64_t value) {
    if (value <= 1ULL) {
        return 1ULL;
    }
    if (value > (std::numeric_limits<std::uint64_t>::max() >> 1U) + 1U)
        throw SuffixCapacityError("bucket count exceeds representable power of two");
    --value;
    for (std::uint32_t shift = 1U; shift < 64U; shift <<= 1U) {
        value |= value >> shift;
    }
    return value + 1ULL;
}

// During BFS the index identifies an exact witness. Once BFS finishes,
// reuse it for the assigned device slot. Runtime queries need only the suffix.
struct IndexedSolvedSuffix {
    std::uint64_t moves;
    std::uint32_t builder_index;
    std::uint8_t len;

    PackedSuffix suffix() const { return {moves, len}; }
};

using SolvedSuffixMap = std::unordered_map<Hash128, IndexedSolvedSuffix, Hash128Hasher>;

struct HostSolvedNeighborhood {
    std::uint32_t radius = 0;
    std::uint32_t bucket_count = 0;
    std::uint64_t entry_count = 0;
    std::uint64_t slot_count = 0;
    std::uint64_t device_bytes = 0;
    std::vector<std::uint32_t> fingerprints;
    std::vector<Hash128> hashes;
    SolvedSuffixMap suffix_by_hash;

    bool enabled() const {
        return radius != 0U && !fingerprints.empty() && !hashes.empty();
    }
};

struct SolvedNeighborhoodRuntime {
    std::uint32_t radius = 0;
    std::uint32_t bucket_count = 0;
    std::uint64_t entry_count = 0;
    std::uint64_t slot_count = 0;
    std::uint64_t device_bytes = 0;
    std::uint32_t* device_fingerprints = nullptr;
    Hash128* device_hashes = nullptr;
    SolvedSuffixMap suffix_by_hash;

    bool enabled() const {
        return radius != 0U && device_fingerprints != nullptr && device_hashes != nullptr;
    }

    SolvedNeighborhoodDeviceTable device_table() const {
        SolvedNeighborhoodDeviceTable table{};
        table.fingerprint_slots = device_fingerprints;
        table.hash_slots = device_hashes;
        table.bucket_mask = bucket_count == 0U ? 0U : bucket_count - 1U;
        table.enabled = enabled() ? 1U : 0U;
        return table;
    }

    PackedSuffix suffix_for(Hash128 hash) const {
        if (!enabled()) {
            return PackedSuffix{};
        }
        const auto found = suffix_by_hash.find(hash);
        if (found == suffix_by_hash.end()) {
            throw std::runtime_error("solved neighborhood hit is missing CPU suffix");
        }
        return found->second.suffix();
    }

    void destroy() {
        if (device_fingerprints != nullptr) {
            cudaFree(device_fingerprints);
        }
        if (device_hashes != nullptr) {
            cudaFree(device_hashes);
        }
        device_fingerprints = nullptr;
        device_hashes = nullptr;
        device_bytes = 0;
        slot_count = 0;
        bucket_count = 0;
        entry_count = 0;
        suffix_by_hash.clear();
    }

    void overwrite_from_host_same_shape(HostSolvedNeighborhood&& source) {
        if (!enabled()) {
            throw std::runtime_error("stable solved neighborhood arena is not initialized");
        }
        if (!source.enabled()) {
            throw std::runtime_error("cannot overwrite stable solved neighborhood with disabled source");
        }
        if (radius != source.radius ||
            bucket_count != source.bucket_count ||
            slot_count != source.slot_count) {
            throw std::runtime_error(
                "stable solved neighborhood shape changed: radius/buckets/slots must stay fixed");
        }
        BEAM_CUDA_CHECK(cudaMemcpy(
            device_fingerprints,
            source.fingerprints.data(),
            slot_count * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice));
        BEAM_CUDA_CHECK(cudaMemcpy(
            device_hashes,
            source.hashes.data(),
            slot_count * sizeof(Hash128),
            cudaMemcpyHostToDevice));
        entry_count = source.entry_count;
        device_bytes = source.device_bytes;
        suffix_by_hash = std::move(source.suffix_by_hash);
    }
};

// The map owns the entries. Pointers remain valid across rehashes, unlike
// iterators. Insertion order fixes both the first shortest suffix and packing.
using SolvedBuildOrder = std::deque<SolvedSuffixMap::value_type*>;

bool assign_neighborhood_slots(const SolvedBuildOrder& order, std::uint32_t bucket_count) {
    static_assert(SOLVED_NEIGHBORHOOD_BUCKET_SIZE <= std::numeric_limits<std::uint8_t>::max());
    std::vector<std::uint8_t> used(bucket_count);
    const auto mask = bucket_count - 1U;
    for (auto* entry : order) {
        const auto hash = entry->first;
        auto b = static_cast<std::uint32_t>(hash128_bucket_key_0(hash)) & mask;
        if (used[b] == SOLVED_NEIGHBORHOOD_BUCKET_SIZE) {
            b = static_cast<std::uint32_t>(hash128_bucket_key_1(hash)) & mask;
            if (used[b] == SOLVED_NEIGHBORHOOD_BUCKET_SIZE) return false;
        }
        entry->second.builder_index = b * SOLVED_NEIGHBORHOOD_BUCKET_SIZE + used[b]++;
    }
    return true;
}

HostSolvedNeighborhood build_solved_neighborhood_host(
    const State128& central_state,
    const std::vector<std::uint8_t>& generators,
    const ZobristTable& zobrist,
    std::uint32_t radius,
    std::uint64_t max_entries,
    std::uint32_t fixed_bucket_count = 0,
    std::uint64_t max_table_bytes = std::numeric_limits<std::uint64_t>::max()) {
    HostSolvedNeighborhood host;
    host.radius = radius;
    if (!radius) return host;
    validate_suffix_radius(radius);
    validate_suffix_generators(generators);
    if (fixed_bucket_count && (fixed_bucket_count & (fixed_bucket_count - 1U)))
        throw std::invalid_argument("fixed solved neighborhood bucket count must be a power of two");

    // The kernel uses a uint32 slot index, including the offset within a bucket.
    constexpr std::uint64_t slots_per_bucket = SOLVED_NEIGHBORHOOD_BUCKET_SIZE;
    constexpr std::uint64_t slot_bytes = sizeof(std::uint32_t) + sizeof(Hash128);
    constexpr std::uint64_t addressable =
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1ULL;
    const auto max_slots = std::min<std::uint64_t>({
        addressable, max_table_bytes / slot_bytes, host.hashes.max_size(), host.fingerprints.max_size()});
    const auto max_buckets = max_slots / slots_per_bucket;
    if (!max_buckets || fixed_bucket_count > max_buckets)
        throw SuffixCapacityError("solved neighborhood exceeds slot or table byte budget");

    // Dynamic packing starts at bit_ceil(entry_count) buckets. A fixed
    // preallocated arena instead admits up to four keys per bucket.
    const auto entry_capacity = fixed_bucket_count
        ? fixed_bucket_count * slots_per_bucket : next_power_of_two_u64(max_buckets + 1ULL) / 2ULL;
    SolvedBuildOrder order;
    {
        std::deque<State128> states;
        const auto insert = [&](const State128& state, Hash128 hash, PackedSuffix suffix) {
            if (max_entries && states.size() >= max_entries)
                throw SuffixCapacityError("solved neighborhood exceeded BEAM_SOLVED_NEIGHBORHOOD_MAX_ENTRIES");
            if (states.size() >= entry_capacity || states.size() >= states.max_size() ||
                order.size() >= order.max_size() || order.size() >= host.suffix_by_hash.max_size())
                throw SuffixCapacityError("solved neighborhood exceeds its addressable capacity");
            const IndexedSolvedSuffix value{
                suffix.moves, static_cast<std::uint32_t>(states.size()), suffix.len};
            const auto entry = host.suffix_by_hash.emplace(hash, value);
            states.push_back(state);
            order.push_back(&*entry.first);
        };
        insert(central_state, hash_state(central_state, zobrist), {});
        for (std::size_t i = 0; i < states.size(); ++i) {
            const auto suffix = order[i]->second.suffix();
            if (suffix.len == radius) break;
            for (std::uint8_t move = 0; move < MOVE_COUNT; ++move) {
                const auto predecessor = apply_inverse_move_flat_host(states[i], generators, move);
                const auto hash = hash_state(predecessor, zobrist);
                const auto found = host.suffix_by_hash.find(hash);
                if (found != host.suffix_by_hash.end()) {
                    if (!states_equal_storage(predecessor, states[found->second.builder_index]))
                        throw SolvedNeighborhoodCollision("distinct K1 states share one Hash128");
                    continue;
                }
                insert(predecessor, hash, prepend_suffix_move(suffix, move));
            }
        }
    }

    host.entry_count = order.size();
    std::uint64_t buckets = fixed_bucket_count
        ? fixed_bucket_count : next_power_of_two_u64(host.entry_count);
    // Retry only the small occupancy pass. The two large arrays are built once.
    for (;;) {
        if (buckets > max_buckets)
            throw SuffixCapacityError("solved neighborhood exceeds slot or table byte budget");
        host.bucket_count = static_cast<std::uint32_t>(buckets);
        if (assign_neighborhood_slots(order, host.bucket_count)) break;
        if (fixed_bucket_count)
            throw SuffixCapacityError("solved neighborhood does not fit stable fixed bucket arena");
        buckets *= 2ULL;
    }
    host.slot_count = buckets * slots_per_bucket;
    host.device_bytes = host.slot_count * slot_bytes;
    host.fingerprints.resize(host.slot_count);
    host.hashes.resize(host.slot_count);
    for (const auto* entry : order) {
        const auto slot = entry->second.builder_index;
        host.fingerprints[slot] = hash128_fingerprint32(entry->first);
        host.hashes[slot] = entry->first;
    }
    return host;
}

HostSolvedNeighborhood build_solved_neighborhood_host(
    const State128& central_state,
    const std::vector<std::uint8_t>& generators,
    const ZobristTable& zobrist,
    std::uint32_t fixed_bucket_count = 0) {
    const auto radius = env_u32("BEAM_SOLVED_NEIGHBORHOOD_RADIUS", 0);
    const auto max_entries = radius ? env_u64("BEAM_SOLVED_NEIGHBORHOOD_MAX_ENTRIES", 0) : 0ULL;
    return build_solved_neighborhood_host(
        central_state, generators, zobrist, radius, max_entries, fixed_bucket_count);
}

SolvedNeighborhoodRuntime upload_solved_neighborhood_runtime(HostSolvedNeighborhood&& source) {
    // Own the staging arrays here so they are released immediately after H2D,
    // even when the caller's moved-from host object outlives the search.
    auto host = std::move(source);
    SolvedNeighborhoodRuntime runtime;
    runtime.radius = host.radius;
    runtime.bucket_count = host.bucket_count;
    runtime.entry_count = host.entry_count;
    runtime.slot_count = host.slot_count;
    runtime.device_bytes = host.device_bytes;
    runtime.suffix_by_hash = std::move(host.suffix_by_hash);
    if (!host.enabled()) {
        return runtime;
    }
    try {
        BEAM_CUDA_CHECK(cudaMalloc(&runtime.device_fingerprints, host.fingerprints.size() * sizeof(std::uint32_t)));
        BEAM_CUDA_CHECK(cudaMalloc(&runtime.device_hashes, host.hashes.size() * sizeof(Hash128)));
        BEAM_CUDA_CHECK(cudaMemcpy(
            runtime.device_fingerprints,
            host.fingerprints.data(),
            host.fingerprints.size() * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice));
        BEAM_CUDA_CHECK(cudaMemcpy(
            runtime.device_hashes,
            host.hashes.data(),
            host.hashes.size() * sizeof(Hash128),
            cudaMemcpyHostToDevice));
    } catch (...) {
        runtime.destroy();
        throw;
    }
    return runtime;
}

SolvedNeighborhoodRuntime build_solved_neighborhood_runtime(
    const State128& central_state,
    const std::vector<std::uint8_t>& generators,
    const ZobristTable& zobrist,
    std::uint32_t fixed_bucket_count = 0) {
    return upload_solved_neighborhood_runtime(
        build_solved_neighborhood_host(central_state, generators, zobrist, fixed_bucket_count));
}

class RepairSolvedNeighborhoodPrefetch {
public:
    RepairSolvedNeighborhoodPrefetch(
        const std::vector<RepairTask>& tasks,
        const std::vector<std::uint8_t>& generators,
        const ZobristTable& zobrist,
        std::uint32_t fixed_bucket_count,
        std::size_t begin_index,
        std::size_t capacity)
        : tasks_(tasks),
          generators_(generators),
          zobrist_(zobrist),
          fixed_bucket_count_(fixed_bucket_count),
          next_index_(begin_index),
          capacity_(capacity) {
        if (capacity_ != 0U && next_index_ < tasks_.size()) {
            worker_ = std::thread([this]() { run(); });
        }
    }

    RepairSolvedNeighborhoodPrefetch(const RepairSolvedNeighborhoodPrefetch&) = delete;
    RepairSolvedNeighborhoodPrefetch& operator=(const RepairSolvedNeighborhoodPrefetch&) = delete;

    ~RepairSolvedNeighborhoodPrefetch() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    bool enabled() const {
        return worker_.joinable();
    }

    HostSolvedNeighborhood take(std::size_t task_index) {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this, task_index]() {
            return exception_ != nullptr || stop_ || (!queue_.empty() && queue_.front().first == task_index);
        });
        if (exception_ != nullptr) {
            std::rethrow_exception(exception_);
        }
        if (queue_.empty() || queue_.front().first != task_index) {
            throw std::runtime_error("repair K1 prefetch stopped before requested task was ready");
        }
        HostSolvedNeighborhood host = std::move(queue_.front().second);
        queue_.pop_front();
        cv_.notify_all();
        return host;
    }

private:
    void run() {
        try {
            while (true) {
                std::size_t task_index = 0;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    cv_.wait(lock, [this]() {
                        return stop_ || queue_.size() < capacity_ || next_index_ >= tasks_.size();
                    });
                    if (stop_ || next_index_ >= tasks_.size()) {
                        return;
                    }
                    task_index = next_index_++;
                }
                HostSolvedNeighborhood host = build_solved_neighborhood_host(
                    tasks_[task_index].target_state,
                    generators_,
                    zobrist_,
                    fixed_bucket_count_);
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    queue_.emplace_back(task_index, std::move(host));
                }
                cv_.notify_all();
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                exception_ = std::current_exception();
            }
            cv_.notify_all();
        }
    }

    const std::vector<RepairTask>& tasks_;
    const std::vector<std::uint8_t>& generators_;
    const ZobristTable& zobrist_;
    std::uint32_t fixed_bucket_count_ = 0;
    std::size_t next_index_ = 0;
    std::size_t capacity_ = 0;
    std::deque<std::pair<std::size_t, HostSolvedNeighborhood>> queue_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread worker_;
    std::exception_ptr exception_;
    bool stop_ = false;
};

struct Stream2SuffixRuntime {
    std::uint32_t radius = 0;
    std::uint32_t backend = STREAM2_SUFFIX_BACKEND_BASE_GENERATORS;
    std::string backend_name = "base_generators";
    std::uint64_t entry_count = 0;
    std::uint64_t device_bytes = 0;
    std::vector<std::uint64_t> packed_moves;
    std::vector<std::uint8_t> lengths;
    std::uint64_t* device_packed_moves = nullptr;
    std::uint8_t* device_lengths = nullptr;
    std::uint8_t* device_composed_permutations = nullptr;

    bool enabled() const {
        return radius != 0U &&
            device_packed_moves != nullptr &&
            device_lengths != nullptr &&
            !lengths.empty();
    }

    Stream2SuffixDeviceTable device_table() const {
        Stream2SuffixDeviceTable table{};
        table.packed_moves = device_packed_moves;
        table.lengths = device_lengths;
        table.composed_permutations = device_composed_permutations;
        table.suffix_count = static_cast<std::uint32_t>(lengths.size());
        table.backend = backend;
        table.enabled = enabled() ? 1U : 0U;
        return table;
    }

    PackedSuffix suffix_for(std::uint32_t suffix_id) const {
        if (suffix_id == 0U && lengths.empty()) return {};
        if (suffix_id >= lengths.size()) {
            throw std::runtime_error("stream2 suffix id exceeds suffix table");
        }
        return {packed_moves[suffix_id], lengths[suffix_id]};
    }

    std::uint8_t suffix_len(std::uint32_t suffix_id) const {
        return suffix_for(suffix_id).len;
    }

    void destroy() {
        if (device_packed_moves != nullptr) {
            cudaFree(device_packed_moves);
        }
        if (device_lengths != nullptr) {
            cudaFree(device_lengths);
        }
        if (device_composed_permutations != nullptr) {
            cudaFree(device_composed_permutations);
        }
        device_packed_moves = nullptr;
        device_lengths = nullptr;
        device_composed_permutations = nullptr;
        device_bytes = 0;
        entry_count = 0;
        packed_moves.clear();
        lengths.clear();
    }
};

std::uint32_t parse_stream2_suffix_backend(const std::string& backend) {
    if (backend == "base_generators") {
        return STREAM2_SUFFIX_BACKEND_BASE_GENERATORS;
    }
    if (backend == "composed_permutations") {
        return STREAM2_SUFFIX_BACKEND_COMPOSED_PERMUTATIONS;
    }
    throw std::runtime_error(
        "BEAM_STREAM2_SUFFIX_BACKEND must be base_generators or composed_permutations");
}

// The empty suffix is ID zero. In breadth-first generator order the children
// of ID i occupy [i*M+1, i*M+M], so N(r+1)=M*N(r)+1 including the root.
std::uint64_t checked_stream2_suffix_count(std::uint32_t radius, std::uint64_t max_count) {
    if (!radius) return 0;
    validate_suffix_radius(radius);
    std::uint64_t limit = std::numeric_limits<std::uint32_t>::max();
    if (max_count) limit = std::min(limit, max_count);
    std::uint64_t count = 1;
    for (std::uint32_t depth = 0; depth < radius; ++depth) {
        if (count > (limit - 1ULL) / MOVE_COUNT)
            throw SuffixCapacityError("stream2 suffix table exceeds uint32 or BEAM_STREAM2_SUFFIX_MAX_COUNT");
        count = count * MOVE_COUNT + 1ULL;
    }
    return count;
}

Stream2SuffixRuntime build_stream2_suffix_runtime(
    const std::vector<std::uint8_t>& generators,
    std::uint32_t radius,
    const std::string& backend_name,
    std::uint64_t max_count) {
    Stream2SuffixRuntime runtime;
    runtime.radius = radius;
    runtime.backend_name = backend_name;
    runtime.backend = parse_stream2_suffix_backend(backend_name);
    if (!radius) return runtime;
    validate_suffix_generators(generators);
    const bool composed = runtime.backend == STREAM2_SUFFIX_BACKEND_COMPOSED_PERMUTATIONS;
    std::vector<std::uint8_t> permutations;
    const auto count = checked_stream2_suffix_count(radius, max_count);
    const auto row_bytes = sizeof(std::uint64_t) + sizeof(std::uint8_t) +
        (composed ? STATE_STORAGE_LEN : 0U);
    if (count > runtime.packed_moves.max_size() || count > runtime.lengths.max_size() ||
        count > std::numeric_limits<std::size_t>::max() / row_bytes ||
        (composed && count > permutations.max_size() / STATE_STORAGE_LEN))
        throw SuffixCapacityError("stream2 suffix table byte size exceeds host address space");

    runtime.entry_count = count;
    runtime.device_bytes = count * row_bytes;
    runtime.packed_moves.resize(count);
    runtime.lengths.resize(count);
    if (composed) {
        permutations.resize(count * STATE_STORAGE_LEN);
        for (std::size_t p = 0; p < STATE_STORAGE_LEN; ++p)
            permutations[p] = static_cast<std::uint8_t>(p);
    }
    // Write each word straight to the two resident columns. A composed
    // permutation extends its parent's gather by just the appended move.
    for (std::size_t id = 1; id < count; ++id) {
        const auto parent = (id - 1U) / MOVE_COUNT;
        const auto move = static_cast<std::uint8_t>((id - 1U) % MOVE_COUNT);
        const auto suffix = append_suffix_move(
            {runtime.packed_moves[parent], runtime.lengths[parent]}, move);
        runtime.packed_moves[id] = suffix.moves;
        runtime.lengths[id] = suffix.len;
        if (composed) {
            const auto* previous = permutations.data() + parent * STATE_STORAGE_LEN;
            const auto* generator = generators.data() + move * STATE_STORAGE_LEN;
            auto* row = permutations.data() + id * STATE_STORAGE_LEN;
            for (std::size_t p = 0; p < STATE_STORAGE_LEN; ++p)
                row[p] = previous[generator[p]];
        }
    }

    try {
        const auto move_bytes = runtime.packed_moves.size() * sizeof(std::uint64_t);
        BEAM_CUDA_CHECK(cudaMalloc(&runtime.device_packed_moves, move_bytes));
        BEAM_CUDA_CHECK(cudaMalloc(&runtime.device_lengths, runtime.lengths.size()));
        BEAM_CUDA_CHECK(cudaMemcpy(runtime.device_packed_moves, runtime.packed_moves.data(),
                                   move_bytes, cudaMemcpyHostToDevice));
        BEAM_CUDA_CHECK(cudaMemcpy(runtime.device_lengths, runtime.lengths.data(),
                                   runtime.lengths.size(), cudaMemcpyHostToDevice));
        if (composed) {
            BEAM_CUDA_CHECK(cudaMalloc(&runtime.device_composed_permutations, permutations.size()));
            BEAM_CUDA_CHECK(cudaMemcpy(runtime.device_composed_permutations, permutations.data(),
                                       permutations.size(), cudaMemcpyHostToDevice));
        }
    } catch (...) {
        runtime.destroy();
        throw;
    }
    return runtime;
}

Stream2SuffixRuntime build_stream2_suffix_runtime(const std::vector<std::uint8_t>& generators) {
    const auto radius = env_u32("BEAM_STREAM2_SUFFIX_RADIUS", 0);
    const char* backend = std::getenv("BEAM_STREAM2_SUFFIX_BACKEND");
    const auto max_count = radius ? env_u64("BEAM_STREAM2_SUFFIX_MAX_COUNT", 0) : 0ULL;
    return build_stream2_suffix_runtime(generators, radius,
        backend && *backend ? backend : "base_generators", max_count);
}

const char* track_location_name(std::uint32_t location) {
    switch (location) {
        case 1U:
            return "clean";
        case 2U:
            return "dirty";
        case 3U:
            return "active_spill";
        case 4U:
            return "inactive_spill";
        case 0U:
            return "none";
        default:
            return "unknown";
    }
}

const char* track_stream4_phase_name(std::uint32_t phase) {
    switch (phase) {
        case 1U:
            return "after_stream3";
        case 2U:
            return "stream4_input";
        case 3U:
            return "stream4_output";
        default:
            return "unknown";
    }
}

#if BEAM_DEBUG_PATH_TRACE || BEAM_DEBUG_INFERENCE_TRACE
void require_nccl(ncclResult_t status, const char* op);

bool track_candidate_less_host(CandidateMeta a, CandidateMeta b) {
    if (a.score_key != b.score_key) {
        return a.score_key < b.score_key;
    }
    if (a.parent_idx != b.parent_idx) {
        return a.parent_idx < b.parent_idx;
    }
    return a.route_packed < b.route_packed;
}

struct TrackedSolutionPrefix {
    std::vector<std::uint8_t> moves;
    std::vector<Hash128> prefix_hashes;
    std::vector<bool> survived;
    std::vector<std::uint64_t> final_indices;
    std::vector<std::uint32_t> final_owner_ranks;
    bool enabled = false;
    bool stop_after_path = false;
    std::uint32_t missing_stop_extra_depths = UINT32_MAX;
    bool has_first_missing_depth = false;
    std::uint64_t first_missing_depth = UINT32_MAX;
    std::uint32_t last_match_count = 0;
    std::uint64_t last_first_index = 0;
    std::uint64_t last_best_index = 0;
    CandidateMeta last_best_candidate{};
    State128 final_state{};
    Hash128 final_hash{};
    bool final_state_valid = false;

    void initialize(
        std::uint64_t puzzle_id,
        const State128& initial,
        const std::vector<std::uint8_t>& generators,
        const ZobristTable& zobrist,
        const std::vector<std::string>& move_names) {
        const char* path_env = std::getenv("BEAM_TRACK_SOLUTION_PATH");
        if (path_env == nullptr || path_env[0] == '\0') {
            return;
        }
        enabled = true;
        stop_after_path = env_bool("BEAM_STOP_AFTER_TRACKED_PATH", false);
        if (env_present("BEAM_STOP_AFTER_TRACKED_MISSING_EXTRA_DEPTHS")) {
            missing_stop_extra_depths =
                env_u32("BEAM_STOP_AFTER_TRACKED_MISSING_EXTRA_DEPTHS", UINT32_MAX);
        }
        moves = parse_solution_path_text(path_env, move_names);
        prefix_hashes.reserve(moves.size());
        survived.assign(moves.size(), false);
        final_indices.assign(moves.size(), UINT64_MAX);
        final_owner_ranks.assign(moves.size(), UINT32_MAX);
        State128 state = initial;
        for (std::uint8_t move : moves) {
            state = apply_move_flat_host(state, generators, move);
            prefix_hashes.push_back(hash_state(state, zobrist));
        }
        final_state = state;
        if (!prefix_hashes.empty()) {
            final_hash = prefix_hashes.back();
            final_state_valid = true;
        }
        std::cout << "track_solution_start=1"
                  << " puzzle_id=" << puzzle_id
                  << " path_len=" << moves.size()
                  << " stop_after_path=" << (stop_after_path ? 1 : 0)
                  << " missing_extra_depths=" << missing_stop_extra_depths
                  << " path=" << path_env << "\n";
    }

    const Hash128* hash_for_depth(std::uint32_t depth) const {
        if (!enabled || depth >= prefix_hashes.size()) {
            return nullptr;
        }
        return &prefix_hashes[depth];
    }

    GeneratedTrackRequest generated_request_for_depth(std::uint32_t depth) const {
        GeneratedTrackRequest request{};
        if (!enabled || depth >= moves.size()) {
            return request;
        }
        if (depth == 0U) {
            request.enabled = true;
            request.parent_idx = 0;
            request.move = moves[depth];
            return request;
        }
        const std::uint64_t parent_idx = final_indices[depth - 1U];
        if (parent_idx == UINT64_MAX) {
            return request;
        }
        request.enabled = true;
        request.parent_idx = parent_idx;
        request.move = moves[depth];
        return request;
    }

    void log_generated(
        std::uint64_t puzzle_id,
        std::uint32_t depth,
        const GeneratedTrackResult& result,
        const std::vector<std::string>& move_names) const {
        if (!enabled || depth >= moves.size()) {
            return;
        }
        const std::int64_t threshold_margin =
            result.found && result.current_threshold != UINT32_THRESHOLD_MAX
                ? static_cast<std::int64_t>(result.score_key) - static_cast<std::int64_t>(result.current_threshold)
                : 0;
        std::cout << "track_solution_generated"
                  << " puzzle_id=" << puzzle_id
                  << " depth=" << depth
                  << " prefix_len=" << depth + 1U
                  << " expected_parent_idx="
                  << (result.enabled ? result.request_parent_idx : UINT64_MAX)
                  << " expected_move=" << move_names[moves[depth]]
                  << " request_enabled=" << (result.enabled ? 1 : 0)
                  << " found=" << (result.found ? 1 : 0)
                  << " ring=" << result.ring
                  << " ring_slot=" << result.ring_slot
                  << " job=" << result.job
                  << " parent_base=" << result.parent_base
                  << " parent_local=" << result.parent_local
                  << " count=" << result.count
                  << " payload_id=" << result.payload_id
                  << " score_ring_offset=" << result.score_ring_offset
                  << " score_key=" << (result.found ? result.score_key : UINT32_THRESHOLD_MAX)
                  << " current_threshold=" << result.current_threshold
                  << " threshold_pass="
                  << (result.found && result.score_key <= result.current_threshold ? 1 : 0)
                  << " threshold_margin=" << threshold_margin
                  << " hash_lo=" << (result.found ? result.hash.lo : UINT64_MAX)
                  << " hash_hi=" << (result.found ? result.hash.hi : UINT64_MAX)
                  << " owner=" << static_cast<std::uint32_t>(result.owner)
                  << " shard=" << result.shard
                  << "\n";
    }

    void log_stream3(
        std::uint64_t puzzle_id,
        std::uint32_t depth,
        const Stream3TrackResult& result,
        const std::vector<std::string>& move_names) const {
        if (!enabled || depth >= moves.size() || !result.enabled) {
            return;
        }
        std::cout << "track_solution_stream3_path"
                  << " puzzle_id=" << puzzle_id
                  << " depth=" << depth
                  << " prefix_len=" << depth + 1U
                  << " expected_move=" << move_names[moves[depth]]
                  << " scanned=" << (result.scanned ? 1 : 0)
                  << " unique_found=" << (result.unique_found ? 1 : 0)
                  << " unique_local=" << result.unique_local
                  << " unique_count=" << result.unique_count
                  << " unique_score_key=" << result.unique_score_key
                  << " unique_payload_id=" << result.unique_payload_id
                  << " unique_parent_idx=" << result.unique_parent_idx
                  << " unique_move=" << static_cast<std::uint32_t>(result.unique_move)
                  << " partition_found=" << (result.partition_found ? 1 : 0)
                  << " partition_local=" << result.partition_local
                  << " local_pending_count=" << result.local_pending_count
                  << " partition_unique_count=" << result.partition_unique_count
                  << " group_offset=" << result.group_offset
                  << " group_raw_count=" << result.group_raw_count
                  << " local_in_group=" << result.local_in_group
                  << " shard_write_count=" << result.shard_write_count
                  << " shard_spill_count=" << result.shard_spill_count
                  << " shard_spill_offset=" << result.shard_spill_offset
                  << " spill_idx=" << result.spill_idx
                  << " spill_capacity=" << result.spill_capacity
                  << " spill_capacity_drop=" << (result.spill_capacity_drop ? 1 : 0)
                  << " clean_count=" << result.clean_count
                  << " dirty_count=" << result.dirty_count
                  << " processing_flag=" << result.processing_flag
                  << " active_spill_count=" << result.active_spill_count
                  << " inactive_spill_count=" << result.inactive_spill_count
                  << "\n";
    }

    void log_stream4(
        std::uint64_t puzzle_id,
        std::uint32_t depth,
        const Stream4TrackResult& result,
        const std::vector<Stream4TrackEvent>& events,
        const std::vector<std::string>& move_names) const {
        if (!enabled || depth >= moves.size() || !result.enabled) {
            return;
        }
        const std::int64_t input_threshold_margin =
            result.input_found && result.input_threshold != UINT32_THRESHOLD_MAX
                ? static_cast<std::int64_t>(result.score_key) - static_cast<std::int64_t>(result.input_threshold)
                : 0;
        std::cout << "track_solution_stream4"
                  << " puzzle_id=" << puzzle_id
                  << " depth=" << depth
                  << " prefix_len=" << depth + 1U
                  << " expected_move=" << move_names[moves[depth]]
                  << " score_key=" << result.score_key
                  << " shard=" << result.shard
                  << " hash_lo=" << result.hash.lo
                  << " hash_hi=" << result.hash.hi
                  << " after_stream3_scanned=" << (result.after_stream3_scanned ? 1 : 0)
                  << " after_stream3_found=" << (result.after_stream3_found ? 1 : 0)
                  << " after_stream3_location=" << track_location_name(result.after_stream3_location)
                  << " after_stream3_local=" << result.after_stream3_local
                  << " after_stream3_clean_count=" << result.after_stream3_clean_count
                  << " after_stream3_dirty_count=" << result.after_stream3_dirty_count
                  << " after_stream3_active_spill_count=" << result.after_stream3_active_spill_count
                  << " after_stream3_inactive_spill_count=" << result.after_stream3_inactive_spill_count
                  << " after_stream3_threshold=" << result.after_stream3_threshold
                  << " input_scan_count=" << result.input_scan_count
                  << " input_found=" << (result.input_found ? 1 : 0)
                  << " input_slot=" << result.input_slot
                  << " input_job=" << result.input_job
                  << " input_location=" << track_location_name(result.input_location)
                  << " input_local=" << result.input_local
                  << " input_clean_count=" << result.input_clean_count
                  << " input_dirty_count=" << result.input_dirty_count
                  << " input_threshold=" << result.input_threshold
                  << " input_threshold_pass="
                  << (result.input_found && result.score_key <= result.input_threshold ? 1 : 0)
                  << " input_threshold_margin=" << input_threshold_margin
                  << " output_scan_count=" << result.output_scan_count
                  << " output_found=" << (result.output_found ? 1 : 0)
                  << " output_slot=" << result.output_slot
                  << " output_job=" << result.output_job
                  << " output_local=" << result.output_local
                  << " output_clean_count=" << result.output_clean_count
                  << " output_dirty_count=" << result.output_dirty_count
                  << " output_threshold=" << result.output_threshold
                  << "\n";
        for (std::uint32_t event_index = 0; event_index < events.size(); ++event_index) {
            const Stream4TrackEvent& event = events[event_index];
            const std::int64_t threshold_margin =
                event.found && event.threshold != UINT32_THRESHOLD_MAX
                    ? static_cast<std::int64_t>(event.score_key) - static_cast<std::int64_t>(event.threshold)
                    : 0;
            std::cout << "track_solution_stream4_event"
                      << " puzzle_id=" << puzzle_id
                      << " depth=" << depth
                      << " prefix_len=" << depth + 1U
                      << " event_index=" << event_index
                      << " phase=" << track_stream4_phase_name(event.phase)
                      << " found=" << (event.found ? 1 : 0)
                      << " shard=" << event.shard
                      << " slot=" << event.slot
                      << " job=" << event.job
                      << " location=" << track_location_name(event.location)
                      << " local=" << event.local
                      << " clean_count=" << event.clean_count
                      << " dirty_count=" << event.dirty_count
                      << " active_spill_count=" << event.active_spill_count
                      << " inactive_spill_count=" << event.inactive_spill_count
                      << " threshold=" << event.threshold
                      << " score_key=" << event.score_key
                      << " threshold_pass=" << (event.found && event.score_key <= event.threshold ? 1 : 0)
                      << " threshold_margin=" << threshold_margin
                      << "\n";
        }
    }

    void log_candidate_fields(
        const char* prefix,
        std::uint64_t puzzle_id,
        std::uint32_t depth,
        std::uint32_t prefix_len,
        bool found,
        std::uint32_t matches,
        std::uint64_t first_index,
        std::uint64_t best_index,
        std::uint32_t best_score_key,
        std::uint32_t final_threshold,
        std::uint64_t parent_idx,
        std::uint32_t route_packed,
        std::uint32_t shard,
        std::uint32_t local,
        std::uint32_t final_candidate_count,
        const std::vector<std::string>& move_names) {
        const std::uint8_t move = found ? unpack_move(route_packed) : 0U;
        const std::uint16_t source_rank = found ? unpack_source_rank(route_packed) : 0U;
        const std::uint8_t owner = found ? unpack_owner(route_packed) : 0U;
        const bool expected_move_valid = depth < moves.size() && moves[depth] < move_names.size();
        const bool move_valid = found && move < move_names.size();
        const std::int64_t threshold_margin =
            found && final_threshold != UINT32_THRESHOLD_MAX
                ? static_cast<std::int64_t>(best_score_key) - static_cast<std::int64_t>(final_threshold)
                : 0;
        std::cout << prefix
                  << " puzzle_id=" << puzzle_id
                  << " depth=" << depth
                  << " prefix_len=" << prefix_len
                  << " expected_move="
                  << (expected_move_valid ? move_names[moves[depth]] : "")
                  << " found=" << (found ? 1 : 0)
                  << " matches=" << matches
                  << " first_index=" << first_index
                  << " best_index=" << best_index
                  << " best_score_key=" << (found ? best_score_key : UINT32_THRESHOLD_MAX)
                  << " final_threshold=" << final_threshold
                  << " threshold_pass="
                  << (found && best_score_key <= final_threshold ? 1 : 0)
                  << " threshold_margin=" << threshold_margin
                  << " parent_idx=" << (found ? parent_idx : UINT64_MAX)
                  << " route_packed=" << (found ? route_packed : UINT32_MAX)
                  << " source_rank=" << static_cast<std::uint32_t>(source_rank)
                  << " owner=" << static_cast<std::uint32_t>(owner)
                  << " move=" << static_cast<std::uint32_t>(move)
                  << " move_name=" << (move_valid ? move_names[move] : "")
                  << " shard=" << shard
                  << " local=" << local
                  << " final_candidate_count=" << final_candidate_count
                  << "\n";
    }

    void log_prefinal(
        std::uint64_t puzzle_id,
        std::uint32_t depth,
        const FinalizeDepthState& final_state,
        const std::vector<std::string>& move_names) {
        if (!enabled || depth >= prefix_hashes.size() || !final_state.tracked_prefinal_enabled) {
            return;
        }
        const bool found = final_state.tracked_prefinal_matches != 0U;
        log_candidate_fields(
            "track_solution_prefinal",
            puzzle_id,
            depth,
            depth + 1U,
            found,
            final_state.tracked_prefinal_matches,
            final_state.tracked_prefinal_first_index,
            final_state.tracked_prefinal_best_index,
            final_state.tracked_prefinal_best_score_key,
            final_state.final_threshold,
            final_state.tracked_prefinal_best_parent_idx,
            final_state.tracked_prefinal_best_route_packed,
            final_state.tracked_prefinal_best_shard,
            final_state.tracked_prefinal_best_local,
            final_state.final_candidate_count,
            move_names);
    }

    void scan_depth(
        std::uint64_t puzzle_id,
        std::uint32_t depth,
        const CandidateMeta* candidates,
        std::uint32_t count,
        std::uint32_t final_threshold,
        const std::vector<std::string>& move_names,
        bool mark_missing) {
        if (!enabled || depth >= prefix_hashes.size()) {
            return;
        }
        last_match_count = 0;
        last_first_index = 0;
        last_best_index = 0;
        last_best_candidate = CandidateMeta{};
        const Hash128 target = prefix_hashes[depth];
        std::uint32_t match_count = 0;
        std::uint32_t best_score = UINT32_THRESHOLD_MAX;
        std::uint64_t first_index = 0;
        std::uint64_t best_index = 0;
        CandidateMeta best_candidate{};
        for (std::uint32_t i = 0; i < count; ++i) {
            const CandidateMeta& candidate = candidates[i];
            if (candidate.hash == target) {
                if (match_count == 0U) {
                    first_index = i;
                    best_index = i;
                    best_candidate = candidate;
                    best_score = candidate.score_key;
                } else if (
                    candidate.score_key < best_score ||
                    (candidate.score_key == best_score && candidate.parent_idx < best_candidate.parent_idx) ||
                    (candidate.score_key == best_score && candidate.parent_idx == best_candidate.parent_idx &&
                        candidate.route_packed < best_candidate.route_packed)) {
                    best_index = i;
                    best_candidate = candidate;
                    best_score = candidate.score_key;
                }
                ++match_count;
            }
        }
        survived[depth] = match_count != 0U;
        final_indices[depth] = survived[depth] ? best_index : UINT64_MAX;
        if (survived[depth]) {
            final_owner_ranks[depth] = 0U;
        }
        last_match_count = match_count;
        last_first_index = first_index;
        last_best_index = best_index;
        last_best_candidate = best_candidate;
        if (mark_missing && !survived[depth] && !has_first_missing_depth) {
            has_first_missing_depth = true;
            first_missing_depth = depth;
            std::cout << "track_solution_first_missing"
                      << " puzzle_id=" << puzzle_id
                      << " depth=" << depth
                      << " prefix_len=" << depth + 1U
                      << " stop_after_depth="
                      << (missing_stop_extra_depths == UINT32_MAX
                              ? UINT32_MAX
                              : first_missing_depth + missing_stop_extra_depths)
                      << "\n";
        }
        log_candidate_fields(
            "track_solution_prefix",
            puzzle_id,
            depth,
            depth + 1U,
            survived[depth],
            match_count,
            first_index,
            best_index,
            best_score,
            final_threshold,
            best_candidate.parent_idx,
            best_candidate.route_packed,
            UINT32_MAX,
            UINT32_MAX,
            count,
            move_names);
    }

    void sync_depth_across_ranks(
        std::uint64_t puzzle_id,
        std::uint32_t depth,
        const StaticMemoryPlan& plan,
        StaticDeviceMemory& memory,
        const DispatcherStreams& streams,
        ncclComm_t comm,
        std::uint32_t world_size,
        std::uint32_t rank) {
        if (!enabled || depth >= prefix_hashes.size() || world_size <= 1U) {
            return;
        }
        if (comm == nullptr) {
            throw std::invalid_argument("tracked solution distributed sync requires NCCL communicator");
        }
        constexpr std::uint32_t packet_words = SOLUTION_PACKET_WORDS;
        const std::uint64_t required_words =
            static_cast<std::uint64_t>(packet_words) * (static_cast<std::uint64_t>(world_size) + 1ULL);
        const std::uint64_t scratch_words =
            plan.final_history_buffer_bytes() / sizeof(std::uint64_t);
        if (memory.final.final_candidate_buffer == nullptr || scratch_words < required_words) {
            throw std::runtime_error("tracked solution distributed sync scratch buffer is too small");
        }
        std::uint64_t* scratch = reinterpret_cast<std::uint64_t*>(memory.final.final_candidate_buffer);
        std::uint64_t* packet_send_device = scratch;
        std::uint64_t* packet_recv_device = scratch + packet_words;
        const bool local_found = last_match_count != 0U;
        std::array<std::uint64_t, packet_words> local_packet{
            local_found ? 1ULL : 0ULL,
            static_cast<std::uint64_t>(rank),
            local_found ? last_best_index : 0ULL,
            local_found ? static_cast<std::uint64_t>(last_best_candidate.score_key) : 0ULL,
            local_found ? last_best_candidate.parent_idx : 0ULL,
            local_found ? static_cast<std::uint64_t>(last_best_candidate.route_packed) : 0ULL,
            local_found ? last_best_candidate.hash.lo : 0ULL,
            local_found ? last_best_candidate.hash.hi : 0ULL};
        BEAM_CUDA_CHECK(cudaMemcpyAsync(
            packet_send_device,
            local_packet.data(),
            packet_words * sizeof(std::uint64_t),
            cudaMemcpyHostToDevice,
            streams.stream5));
        require_nccl(ncclAllGather(
            packet_send_device,
            packet_recv_device,
            packet_words,
            ncclUint64,
            comm,
            streams.stream5), "ncclAllGather tracked solution packet");
        std::vector<std::uint64_t> packets(static_cast<std::uint64_t>(packet_words) * world_size);
        BEAM_CUDA_CHECK(cudaMemcpyAsync(
            packets.data(),
            packet_recv_device,
            packets.size() * sizeof(std::uint64_t),
            cudaMemcpyDeviceToHost,
            streams.stream5));
        BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));

        bool global_found = false;
        std::uint32_t owner_rank = UINT32_MAX;
        std::uint64_t owner_index = UINT64_MAX;
        CandidateMeta best_candidate{Hash128{UINT64_MAX, UINT64_MAX}, UINT64_MAX, UINT32_MAX, UINT32_MAX};
        for (std::uint32_t peer = 0; peer < world_size; ++peer) {
            const std::uint64_t* packet = packets.data() + static_cast<std::uint64_t>(peer) * packet_words;
            if (packet[0] == 0ULL) {
                continue;
            }
            CandidateMeta candidate{};
            candidate.score_key = static_cast<std::uint32_t>(packet[3]);
            candidate.parent_idx = packet[4];
            candidate.route_packed = static_cast<std::uint32_t>(packet[5]);
            candidate.hash = Hash128{packet[6], packet[7]};
            if (!global_found || track_candidate_less_host(candidate, best_candidate)) {
                global_found = true;
                owner_rank = static_cast<std::uint32_t>(packet[1]);
                owner_index = packet[2];
                best_candidate = candidate;
            }
        }

        survived[depth] = global_found;
        final_owner_ranks[depth] = owner_rank;
        final_indices[depth] = global_found && owner_rank == rank ? owner_index : UINT64_MAX;
        std::cout << "track_solution_distributed"
                  << " puzzle_id=" << puzzle_id
                  << " depth=" << depth
                  << " prefix_len=" << depth + 1U
                  << " local_rank=" << rank
                  << " global_found=" << (global_found ? 1 : 0)
                  << " owner_rank=" << owner_rank
                  << " owner_local_index=" << owner_index
                  << " local_found=" << (local_found ? 1 : 0)
                  << " local_matches=" << last_match_count
                  << " continue_on_this_rank=" << (final_indices[depth] != UINT64_MAX ? 1 : 0)
                  << "\n";
        if (!global_found && !has_first_missing_depth) {
            has_first_missing_depth = true;
            first_missing_depth = depth;
            std::cout << "track_solution_first_missing"
                      << " puzzle_id=" << puzzle_id
                      << " depth=" << depth
                      << " prefix_len=" << depth + 1U
                      << " stop_after_depth="
                      << (missing_stop_extra_depths == UINT32_MAX
                              ? UINT32_MAX
                              : first_missing_depth + missing_stop_extra_depths)
                      << "\n";
        }
    }

    bool should_stop_after_missing(std::uint32_t depth) const {
        return enabled &&
            has_first_missing_depth &&
            missing_stop_extra_depths != UINT32_MAX &&
            depth >= first_missing_depth + missing_stop_extra_depths;
    }
};
#else
struct TrackedSolutionPrefix {};
#endif

#include "history/candidate_history.hpp"
static_assert(CpuCandidateHistory::kWriteChunkEntries == history_host::Layout{}.chunk_entries);
static_assert(sizeof(HistoryEntry) == history_host::Layout{}.stored_entry_bytes);

struct ReconstructedSolution {
    std::vector<std::uint8_t> moves;
    std::vector<std::uint64_t> parent_indices;
};

ReconstructedSolution reconstruct_solution_from_history(
    const CpuCandidateHistory& history,
    const CandidateMeta& solved_meta,
    std::uint32_t solved_depth) {
    if (solved_depth == 0U) {
        throw std::runtime_error("solved depth must be positive");
    }
    if (solved_depth > history.depth_files.size() + 1U) {
        throw std::runtime_error("solved depth exceeds stored candidate history");
    }
    ReconstructedSolution solution;
    solution.moves.resize(solved_depth);
    solution.parent_indices.resize(solved_depth);

    HistoryEntry cursor{solved_meta.parent_idx, solved_meta.route_packed, 0U};
    std::uint64_t parent_idx = cursor.parent_idx;
    for (std::uint32_t depth = solved_depth; depth > 0; --depth) {
        const std::uint32_t out = depth - 1U;
        solution.moves[out] = unpack_move(cursor.route_packed);
        solution.parent_indices[out] = parent_idx;
        if (out == 0U) {
            break;
        }
        cursor = history.read_entry(out - 1U, parent_idx);
        parent_idx = cursor.parent_idx;
    }
    return solution;
}

State128 apply_solution_moves(
    const State128& initial,
    const std::vector<std::uint8_t>& moves,
    const std::vector<std::uint8_t>& generators) {
    State128 state = initial;
    clear_state_padding(state);
    for (std::uint8_t move : moves) {
        state = apply_move_flat_host(state, generators, move);
    }
    return state;
}

struct SolvedSnapshotHeader {
    bool found = false;
    std::uint32_t count = 0;
    std::uint32_t overflow = 0;
};

struct SolvedSnapshot {
    bool found = false;
    std::uint64_t count = 0;
    std::uint32_t overflow = 0;
    std::vector<CandidateMeta> meta;
    std::vector<std::uint32_t> depth;
    std::vector<std::uint32_t> suffix;
};

struct SolveBucketRecord {
    std::uint32_t owner_rank = 0;
    std::uint32_t found_depth = 0;
    std::uint64_t total_depth = 0;
    CandidateMeta meta{};
    std::uint32_t suffix_id = 0;
    std::string path;
};

struct SolveBucketRecordLess {
    bool operator()(const SolveBucketRecord& a, const SolveBucketRecord& b) const {
        if (a.total_depth != b.total_depth) return a.total_depth < b.total_depth;
        if (a.owner_rank != b.owner_rank) return a.owner_rank < b.owner_rank;
        if (a.found_depth != b.found_depth) return a.found_depth < b.found_depth;
        if (a.meta.parent_idx != b.meta.parent_idx) return a.meta.parent_idx < b.meta.parent_idx;
        if (a.meta.route_packed != b.meta.route_packed) return a.meta.route_packed < b.meta.route_packed;
        if (a.meta.hash.lo != b.meta.hash.lo) return a.meta.hash.lo < b.meta.hash.lo;
        if (a.meta.hash.hi != b.meta.hash.hi) return a.meta.hash.hi < b.meta.hash.hi;
        return a.suffix_id < b.suffix_id;
    }
};

struct SolveBucketRecordBatch {
    std::vector<SolveBucketRecord> records;
    bool may_have_more = false;
};

// The prefix fits the CLI depth field. Appending a goal suffix can
// cross UINT32_MAX even when the last legal expansion still fits.
std::uint64_t solved_total_depth(
    const SolvedNeighborhoodRuntime& solved_neighborhood,
    const Stream2SuffixRuntime& stream2_suffix,
    const CandidateMeta& meta,
    std::uint32_t prefix_depth,
    std::uint32_t suffix_id) {
    const std::uint32_t stream2_suffix_depth =
        static_cast<std::uint32_t>(stream2_suffix.suffix_len(suffix_id));
    const PackedSuffix suffix = solved_neighborhood.suffix_for(meta.hash);
    return static_cast<std::uint64_t>(prefix_depth) + stream2_suffix_depth + suffix.len;
}

SolvedSnapshot select_best_solved_snapshot(
    const SolvedSnapshot& snapshot,
    const SolvedNeighborhoodRuntime& solved_neighborhood,
    const Stream2SuffixRuntime& stream2_suffix) {
    if (!snapshot.found || snapshot.meta.empty() || snapshot.depth.empty()) {
        return snapshot;
    }
    std::uint32_t best = 0;
    const std::uint32_t first_suffix_id =
        snapshot.suffix.empty() ? 0U : snapshot.suffix[0];
    auto best_total_depth =
        solved_total_depth(
            solved_neighborhood,
            stream2_suffix,
            snapshot.meta[0],
            snapshot.depth[0],
            first_suffix_id);
    for (std::uint32_t i = 1U; i < snapshot.meta.size() && i < snapshot.depth.size(); ++i) {
        const std::uint32_t suffix_id =
            i < snapshot.suffix.size() ? snapshot.suffix[i] : 0U;
        const auto total_depth =
            solved_total_depth(
                solved_neighborhood,
                stream2_suffix,
                snapshot.meta[i],
                snapshot.depth[i],
                suffix_id);
        const CandidateMeta& candidate = snapshot.meta[i];
        const CandidateMeta& incumbent = snapshot.meta[best];
        const std::uint32_t incumbent_suffix_id =
            best < snapshot.suffix.size() ? snapshot.suffix[best] : 0U;
        const bool better =
            total_depth < best_total_depth ||
            (total_depth == best_total_depth && candidate.parent_idx < incumbent.parent_idx) ||
            (total_depth == best_total_depth && candidate.parent_idx == incumbent.parent_idx &&
             candidate.route_packed < incumbent.route_packed) ||
            (total_depth == best_total_depth && candidate.parent_idx == incumbent.parent_idx &&
             candidate.route_packed == incumbent.route_packed &&
             hash_less(candidate.hash, incumbent.hash)) ||
            (total_depth == best_total_depth && candidate.parent_idx == incumbent.parent_idx &&
             candidate.route_packed == incumbent.route_packed &&
             candidate.hash == incumbent.hash &&
             suffix_id < incumbent_suffix_id);
        if (better) {
            best = i;
            best_total_depth = total_depth;
        }
    }
    SolvedSnapshot selected;
    selected.found = true;
    selected.count = snapshot.count;
    selected.overflow = snapshot.overflow;
    selected.meta.push_back(snapshot.meta[best]);
    selected.depth.push_back(snapshot.depth[best]);
    selected.suffix.push_back(best < snapshot.suffix.size() ? snapshot.suffix[best] : 0U);
    return selected;
}

void append_solution_suffixes(
    ReconstructedSolution& solution,
    const Stream2SuffixRuntime& stream2_suffix,
    std::uint32_t suffix_id,
    const SolvedNeighborhoodRuntime& solved_neighborhood,
    Hash128 hash) {
    if (suffix_id != 0U) {
        append_packed_suffix(solution.moves, stream2_suffix.suffix_for(suffix_id));
    }
    if (!solved_neighborhood.enabled()) {
        return;
    }
    const PackedSuffix suffix = solved_neighborhood.suffix_for(hash);
    append_packed_suffix(solution.moves, suffix);
}

void require_nccl(ncclResult_t status, const char* op);

SolvedSnapshotHeader read_solved_snapshot_header(const StaticDeviceMemory& memory) {
    SolvedSnapshotHeader header;
    std::uint32_t flag = 0;
    BEAM_CUDA_CHECK(cudaMemcpy(&flag, memory.solved_flag, sizeof(flag), cudaMemcpyDeviceToHost));
    header.found = flag != 0U;
    if (!header.found) {
        return header;
    }
    BEAM_CUDA_CHECK(cudaMemcpy(
        &header.count,
        memory.solved_count,
        sizeof(header.count),
        cudaMemcpyDeviceToHost));
    BEAM_CUDA_CHECK(cudaMemcpy(
        &header.overflow,
        memory.solved_overflow,
        sizeof(header.overflow),
        cudaMemcpyDeviceToHost));
    return header;
}

#include "solution_pages.cuh"

template<class Filter = std::nullptr_t>
SolvedSnapshot select_from_pages(
    const SolvedPages& pages,
    const SolvedNeighborhoodRuntime& neighborhood,
    const Stream2SuffixRuntime& suffix, Filter filter = nullptr) {
    SolvedSnapshot best;
    const auto count = pages.visit([&](SolvedSnapshot& page) {
        if constexpr (!std::is_same_v<Filter, std::nullptr_t>) {
            std::size_t keep = 0;
            for (std::size_t i = 0; i < page.meta.size(); ++i) {
                if (!filter(page.meta[i], page.suffix[i])) continue;
                page.meta[keep] = page.meta[i];
                page.depth[keep] = page.depth[i];
                page.suffix[keep] = page.suffix[i];
                ++keep;
            }
            if (!keep) return;
            page.meta.resize(keep);
            page.depth.resize(keep);
            page.suffix.resize(keep);
        }
        if (best.found) {
            page.meta.push_back(best.meta.front());
            page.depth.push_back(best.depth.front());
            page.suffix.push_back(best.suffix.front());
        }
        best = select_best_solved_snapshot(page, neighborhood, suffix);
    });
    best.count = count;
    best.overflow = pages.header.overflow;
    return best;
}

// Stream2 uses a local logical parent handle, even when its backpointer
// chain crosses ranks. Read the same slot as the kernel before finalization
// can overwrite it in a single-frontier arena.
State128 solved_parent(const SolvedPages& pages, const CandidateMeta& meta) {
    if (unpack_source_rank(meta.route_packed) != pages.rank ||
        meta.parent_idx >= pages.dispatched || pages.dispatched > pages.plan.frontier_states)
        throw std::logic_error("invalid parent of a Stream2 goal hit");
    auto physical = meta.parent_idx;
    if (const auto* mapping = pages.memory.frontier_logical_to_physical) {
        std::uint32_t slot = 0;
        BEAM_CUDA_CHECK(cudaMemcpy(&slot, mapping + meta.parent_idx, sizeof(slot), cudaMemcpyDeviceToHost));
        physical = slot;
    }
    if (physical >= pages.plan.frontier_states)
        throw std::logic_error("invalid physical slot of a Stream2 goal hit");
    State128 state{};
    BEAM_CUDA_CHECK(cudaMemcpy(&state, pages.memory.current_frontier_states + physical,
                               sizeof(state), cudaMemcpyDeviceToHost));
    return state;
}

SolvedSnapshot select_confirmed_first(
    const SolvedPages& pages, const SolvedNeighborhoodRuntime& neighborhood,
    const Stream2SuffixRuntime& suffix, const State128& goal,
    const std::vector<std::uint8_t>& generators, const ZobristTable& table, bool canonical) {
    auto best = select_from_pages(pages, neighborhood, suffix);
    if (!best.found) return best;

    const auto confirm = [&](CandidateMeta& meta, std::uint32_t& id) {
        const auto parent = solved_parent(pages, meta);
        const auto child = apply_move_flat_host(parent, generators, unpack_move(meta.route_packed));
        const auto match = goal_suffix::confirm(child, goal, table, meta.hash, id,
            suffix.enabled() ? suffix.entry_count : 1ULL, canonical,
            [&](std::uint32_t i) { return i ? suffix.suffix_for(i) : PackedSuffix{}; },
            [&](Hash128 key) -> std::optional<PackedSuffix> {
                if (!neighborhood.enabled()) return PackedSuffix{};
                if (neighborhood.suffix_by_hash.find(key) == neighborhood.suffix_by_hash.end())
                    return std::nullopt;
                return neighborhood.suffix_for(key);
            },
            [&](State128 state, PackedSuffix word) {
                for (std::uint32_t i = 0; i < word.len; ++i)
                    state = apply_move_flat_host(state, generators, packed_suffix_move_host(word, i));
                return state;
            });
        if (!match) return false;
        meta.hash = match->endpoint;
        id = match->id;
        return true;
    };

    // Every reported distance is a lower bound for this candidate: the
    // reported front is no longer than the first exact front, which, if
    // nonempty, must end at distance K1. There is at most one report per
    // (source, parent, move), so a changed suffix cannot break a tie between
    // reports. Normally only this rank's minimum needs a parent read.
    auto& meta = best.meta.front();
    auto& id = best.suffix.front();
    const auto distance = solved_total_depth(neighborhood, suffix, meta, 0, id);
    if (confirm(meta, id)) {
        if (best.count == 1 || solved_total_depth(neighborhood, suffix, meta, 0, id) == distance)
            return best;
    } else if (best.count == 1) {
        return {};
    }
    // A false hit either disappeared or exposed a longer path. Recover
    // every page, including overflow, before selecting the exact minimum.
    return select_from_pages(pages, neighborhood, suffix, confirm);
}

void reset_solved_buffers(const StaticDeviceMemory& memory) {
    const std::uint32_t zero = 0;
    BEAM_CUDA_CHECK(cudaMemcpy(memory.solved_flag, &zero, sizeof(zero), cudaMemcpyHostToDevice));
    BEAM_CUDA_CHECK(cudaMemcpy(memory.stop_flag, &zero, sizeof(zero), cudaMemcpyHostToDevice));
    BEAM_CUDA_CHECK(cudaMemcpy(memory.solved_count, &zero, sizeof(zero), cudaMemcpyHostToDevice));
    BEAM_CUDA_CHECK(cudaMemcpy(memory.solved_overflow, &zero, sizeof(zero), cudaMemcpyHostToDevice));
}

std::uint64_t solve_bucket_gather_records_per_chunk(
    std::uint64_t scratch_words,
    std::uint32_t world_size) {
    constexpr std::uint64_t packet_words = SOLVE_GATHER_WORDS_PER_RECORD;
    if (world_size == 0U) {
        throw std::invalid_argument("solve bucket gather world_size must be positive");
    }
    constexpr std::uint64_t max_host_records_per_chunk = SOLVE_GATHER_MAX_RECORDS;
    const std::uint64_t words_per_record_group =
        packet_words * (static_cast<std::uint64_t>(world_size) + 1ULL);
    return std::min<std::uint64_t>(
        scratch_words / words_per_record_group,
        max_host_records_per_chunk);
}

SolveBucketRecordBatch gather_solve_bucket_record_batch_distributed(
    const SolvedPages& pages,
    const SolvedNeighborhoodRuntime& solved_neighborhood,
    const Stream2SuffixRuntime& stream2_suffix,
    const StaticMemoryPlan& plan,
    StaticDeviceMemory& memory,
    const DispatcherStreams& streams,
    ncclComm_t comm,
    std::uint32_t world_size,
    std::uint32_t rank,
    const SolveBucketRecord* cursor,
    std::size_t batch_limit) {
    constexpr std::uint64_t packet_words = SOLVE_GATHER_WORDS_PER_RECORD;
    if (batch_limit == 0ULL || batch_limit > SOLVE_GATHER_MAX_RECORDS) {
        throw std::invalid_argument("invalid solution selection page size");
    }
    if (memory.final.post_depth_scratch == nullptr) {
        throw std::runtime_error("solve bucket distributed gather scratch buffer is unavailable");
    }
    const std::uint64_t scratch_words =
        plan.post_depth_scratch_bytes / sizeof(std::uint64_t);
    const std::uint64_t exchange_records_per_chunk =
        solve_bucket_gather_records_per_chunk(scratch_words, world_size);
    if (world_size > 1U && exchange_records_per_chunk == 0ULL) {
        throw std::runtime_error("solve bucket distributed gather scratch cannot fit one record chunk");
    }

    const SolveBucketRecordLess less;
    std::set<SolveBucketRecord, SolveBucketRecordLess> local_selected_records;
    pages.visit([&](const SolvedSnapshot& page) {
        for (std::size_t offset = 0; offset < page.meta.size(); ++offset) {
            SolveBucketRecord record;
            record.owner_rank = rank;
            record.found_depth = page.depth[offset];
            record.meta = page.meta[offset];
            record.suffix_id = page.suffix[offset];
            record.total_depth = solved_total_depth(
                solved_neighborhood,
                stream2_suffix,
                record.meta,
                record.found_depth,
                record.suffix_id);
            if (cursor != nullptr && !less(*cursor, record)) {
                continue;
            }
            local_selected_records.insert(record);
            if (local_selected_records.size() > batch_limit) {
                local_selected_records.erase(std::prev(local_selected_records.end()));
            }
        }
    });
    std::vector<SolveBucketRecord> local_selected_vector(
        local_selected_records.begin(), local_selected_records.end());

    // Exactness: every global next-K record is in its rank-local next-K; otherwise K
    // smaller eligible records on that same rank would precede it globally.
    std::set<SolveBucketRecord, SolveBucketRecordLess> selected_records;
    if (world_size <= 1U) {
        selected_records = local_selected_records;
    } else {
        std::uint64_t* scratch = memory.final.post_depth_scratch;
        // All local records have left the temporary view. The old
        // overflow collective is no longer needed. Never pad a sparse
        // result to the requested output limit.
        std::uint64_t span = local_selected_vector.size();
        BEAM_CUDA_CHECK(cudaMemcpyAsync(scratch, &span, sizeof(span),
            cudaMemcpyHostToDevice, streams.stream5));
        require_nccl(ncclAllReduce(scratch, scratch + 1, 1, ncclUint64, ncclMax, comm,
            streams.stream5), "ncclAllReduce solutions per rank");
        BEAM_CUDA_CHECK(cudaMemcpyAsync(&span, scratch + 1, sizeof(span),
            cudaMemcpyDeviceToHost, streams.stream5));
        BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));
        for (std::uint64_t base = 0; base < span; base += exchange_records_per_chunk) {
            const std::uint64_t chunk_records =
                std::min<std::uint64_t>(exchange_records_per_chunk, span - base);
            const std::uint64_t send_words = chunk_records * packet_words;
            const std::uint64_t recv_words = send_words * static_cast<std::uint64_t>(world_size);
            if (send_words + recv_words > scratch_words) {
                throw std::runtime_error("solve bucket distributed gather chunk exceeds fixed scratch");
            }
            std::vector<std::uint64_t> send(static_cast<std::size_t>(send_words), 0ULL);
            for (std::uint64_t offset = 0ULL; offset < chunk_records; ++offset) {
                const std::uint64_t local_index = base + offset;
                if (local_index >= local_selected_vector.size()) {
                    continue;
                }
                const SolveBucketRecord& record =
                    local_selected_vector[static_cast<std::size_t>(local_index)];
                std::uint64_t* packet = send.data() + offset * packet_words;
                packet[0] = 1ULL;
                packet[1] = record.owner_rank;
                packet[2] = record.found_depth;
                packet[3] = record.meta.parent_idx;
                packet[4] = record.meta.route_packed;
                packet[5] = record.meta.hash.lo;
                packet[6] = record.meta.hash.hi;
                packet[7] = record.suffix_id;
            }

            std::uint64_t* send_device = scratch;
            std::uint64_t* recv_device = scratch + send_words;
            BEAM_CUDA_CHECK(cudaMemcpyAsync(
                send_device,
                send.data(),
                send.size() * sizeof(std::uint64_t),
                cudaMemcpyHostToDevice,
                streams.stream5));
            require_nccl(ncclAllGather(
                send_device,
                recv_device,
                static_cast<std::size_t>(send_words),
                ncclUint64,
                comm,
                streams.stream5), "ncclAllGather solve bucket rank-local next-K");
            std::vector<std::uint64_t> recv(static_cast<std::size_t>(recv_words), 0ULL);
            BEAM_CUDA_CHECK(cudaMemcpyAsync(
                recv.data(),
                recv_device,
                recv.size() * sizeof(std::uint64_t),
                cudaMemcpyDeviceToHost,
                streams.stream5));
            BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));

            for (std::uint32_t peer = 0; peer < world_size; ++peer) {
                const std::uint64_t* peer_packets =
                    recv.data() + static_cast<std::uint64_t>(peer) * send_words;
                for (std::uint64_t offset = 0ULL; offset < chunk_records; ++offset) {
                    const std::uint64_t* packet = peer_packets + offset * packet_words;
                    if (packet[0] == 0ULL) {
                        continue;
                    }
                    SolveBucketRecord record;
                    record.owner_rank = static_cast<std::uint32_t>(packet[1]);
                    record.found_depth = static_cast<std::uint32_t>(packet[2]);
                    record.meta.parent_idx = packet[3];
                    record.meta.route_packed = static_cast<std::uint32_t>(packet[4]);
                    record.meta.hash = Hash128{packet[5], packet[6]};
                    record.meta.score_key = GOAL_SCORE_KEY;
                    record.suffix_id = static_cast<std::uint32_t>(packet[7]);
                    record.total_depth = solved_total_depth(
                        solved_neighborhood,
                        stream2_suffix,
                        record.meta,
                        record.found_depth,
                        record.suffix_id);
                    selected_records.insert(record);
                    if (selected_records.size() > batch_limit) {
                        selected_records.erase(std::prev(selected_records.end()));
                    }
                }
            }
        }
    }

    SolveBucketRecordBatch batch;
    batch.records.assign(selected_records.begin(), selected_records.end());
    batch.may_have_more = batch.records.size() == batch_limit;
    return batch;
}

// A rank with an empty local frontier must still participate in later collectives.
// Stop only when every rank has exhausted its frontier.
std::uint32_t propagate_frontier_live(
    std::uint64_t frontier_size, const StaticDeviceMemory& memory,
    const DispatcherStreams& streams, ncclComm_t comm, std::uint32_t world_size,
    bool exclude_trial) {
    std::uint32_t local = beam::calibration::frontier_vote(frontier_size, exclude_trial);
    if (world_size <= 1U) return local;
    if (memory.final.post_depth_scratch == nullptr)
        throw std::runtime_error("frontier live allreduce scratch buffer is unavailable");
    auto* scratch = reinterpret_cast<std::uint32_t*>(memory.final.post_depth_scratch);
    BEAM_CUDA_CHECK(cudaMemcpyAsync(scratch, &local, sizeof(local), cudaMemcpyHostToDevice, streams.stream5));
    require_nccl(ncclAllReduce(scratch, scratch + 1, 1, ncclUint32, ncclMax,
        comm, streams.stream5), "ncclAllReduce frontier live");
    std::uint32_t global = 0;
    BEAM_CUDA_CHECK(cudaMemcpyAsync(&global, scratch + 1, sizeof(global), cudaMemcpyDeviceToHost, streams.stream5));
    BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));
    return global;
}

std::uint32_t propagate_solved_flag(
    const StaticDeviceMemory& memory,
    const DispatcherStreams& streams,
    ncclComm_t comm,
    std::uint32_t world_size) {
    std::uint32_t local = 0;
    BEAM_CUDA_CHECK(cudaMemcpyAsync(
        &local,
        memory.solved_flag,
        sizeof(local),
        cudaMemcpyDeviceToHost,
        streams.stream5));
    BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));
    if (world_size <= 1U) {
        return local;
    }
    if (memory.final.post_depth_scratch == nullptr) {
        throw std::runtime_error("solved flag allreduce scratch buffer is too small");
    }
    auto* scratch = reinterpret_cast<std::uint32_t*>(memory.final.post_depth_scratch);
    BEAM_CUDA_CHECK(cudaMemcpyAsync(
        scratch,
        &local,
        sizeof(local),
        cudaMemcpyHostToDevice,
        streams.stream5));
    require_nccl(ncclAllReduce(
        scratch,
        scratch + 1,
        1,
        ncclUint32,
        ncclMax,
        comm,
        streams.stream5), "ncclAllReduce solved flag");
    std::uint32_t global = 0;
    BEAM_CUDA_CHECK(cudaMemcpyAsync(
        &global,
        scratch + 1,
        sizeof(global),
        cudaMemcpyDeviceToHost,
        streams.stream5));
    BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));
    return global;
}

struct DistributedReconstructionResult {
    bool has_solution = false;
    bool controller_rank = false;
    std::uint32_t controller = 0;
    CandidateMeta solved_meta{};
    std::uint32_t solved_depth = 0;
    std::uint32_t solved_suffix_id = 0;
    ReconstructedSolution solution;
};

DistributedReconstructionResult reconstruct_solution_distributed(
    const CpuCandidateHistory& history,
    const SolvedSnapshot& local_solved,
    const SolvedNeighborhoodRuntime& solved_neighborhood,
    const Stream2SuffixRuntime& stream2_suffix,
    const StaticMemoryPlan& plan,
    StaticDeviceMemory& memory,
    const DispatcherStreams& streams,
    ncclComm_t comm,
    std::uint32_t world_size,
    std::uint32_t rank) {
    if (world_size <= 1U) {
        throw std::invalid_argument("distributed reconstruction requires WORLD_SIZE > 1");
    }
    if (comm == nullptr) {
        throw std::invalid_argument("distributed reconstruction requires NCCL communicator");
    }
    constexpr std::uint32_t packet_words = SOLUTION_PACKET_WORDS;
    constexpr std::uint32_t query_words = SOLUTION_QUERY_WORDS;
    constexpr std::uint32_t response_words = SOLUTION_RESPONSE_WORDS;
    const std::uint64_t scratch_words =
        plan.post_depth_scratch_bytes / sizeof(std::uint64_t);
    const std::uint64_t required_words =
        static_cast<std::uint64_t>(packet_words) * (static_cast<std::uint64_t>(world_size) + 1ULL) +
        query_words + response_words;
    if (scratch_words < required_words || memory.final.post_depth_scratch == nullptr) {
        throw std::runtime_error("distributed reconstruction scratch buffer is too small");
    }

    std::uint64_t* scratch = memory.final.post_depth_scratch;
    std::uint64_t* packet_send_device = scratch;
    std::uint64_t* packet_recv_device = scratch + packet_words;
    std::uint64_t* query_device =
        packet_recv_device + static_cast<std::uint64_t>(packet_words) * world_size;
    std::uint64_t* response_device = query_device + query_words;

    const bool local_found = local_solved.found && !local_solved.meta.empty() && !local_solved.depth.empty();
    const std::uint32_t local_suffix_id =
        local_found && !local_solved.suffix.empty() ? local_solved.suffix.front() : 0U;
    std::array<std::uint64_t, packet_words> local_packet{
        local_found ? 1ULL : 0ULL,
        static_cast<std::uint64_t>(rank),
        local_found ? static_cast<std::uint64_t>(local_solved.depth.front()) : 0ULL,
        local_found ? local_solved.meta.front().parent_idx : 0ULL,
        local_found ? static_cast<std::uint64_t>(local_solved.meta.front().route_packed) : 0ULL,
        local_found ? local_solved.meta.front().hash.lo : 0ULL,
        local_found ? local_solved.meta.front().hash.hi : 0ULL,
        local_found ? static_cast<std::uint64_t>(local_suffix_id) : 0ULL};
    BEAM_CUDA_CHECK(cudaMemcpyAsync(
        packet_send_device,
        local_packet.data(),
        packet_words * sizeof(std::uint64_t),
        cudaMemcpyHostToDevice,
        streams.stream5));
    require_nccl(ncclAllGather(
        packet_send_device,
        packet_recv_device,
        packet_words,
        ncclUint64,
        comm,
        streams.stream5), "ncclAllGather solved packet");
    std::vector<std::uint64_t> packets(static_cast<std::uint64_t>(packet_words) * world_size);
    BEAM_CUDA_CHECK(cudaMemcpyAsync(
        packets.data(),
        packet_recv_device,
        packets.size() * sizeof(std::uint64_t),
        cudaMemcpyDeviceToHost,
        streams.stream5));
    BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));

    DistributedReconstructionResult result;
    bool best_found = false;
    std::uint64_t best_total_depth = 0;
    std::uint32_t best_owner = 0;
    for (std::uint32_t peer = 0; peer < world_size; ++peer) {
        const std::uint64_t* packet = packets.data() + static_cast<std::uint64_t>(peer) * packet_words;
        if (packet[0] == 0ULL) {
            continue;
        }
        CandidateMeta candidate{};
        candidate.parent_idx = packet[3];
        candidate.route_packed = static_cast<std::uint32_t>(packet[4]);
        candidate.hash = Hash128{packet[5], packet[6]};
        candidate.score_key = GOAL_SCORE_KEY;
        const std::uint32_t candidate_depth = static_cast<std::uint32_t>(packet[2]);
        const std::uint32_t candidate_suffix_id = static_cast<std::uint32_t>(packet[7]);
        const auto candidate_total_depth =
            solved_total_depth(
                solved_neighborhood,
                stream2_suffix,
                candidate,
                candidate_depth,
                candidate_suffix_id);
        const bool better =
            !best_found ||
            candidate_total_depth < best_total_depth ||
            (candidate_total_depth == best_total_depth && candidate.parent_idx < result.solved_meta.parent_idx) ||
            (candidate_total_depth == best_total_depth && candidate.parent_idx == result.solved_meta.parent_idx &&
             candidate.route_packed < result.solved_meta.route_packed) ||
            (candidate_total_depth == best_total_depth && candidate.parent_idx == result.solved_meta.parent_idx &&
             candidate.route_packed == result.solved_meta.route_packed &&
             hash_less(candidate.hash, result.solved_meta.hash)) ||
            (candidate_total_depth == best_total_depth && candidate.parent_idx == result.solved_meta.parent_idx &&
             candidate.route_packed == result.solved_meta.route_packed &&
             candidate.hash == result.solved_meta.hash &&
             candidate_suffix_id < result.solved_suffix_id) ||
            (candidate_total_depth == best_total_depth && candidate.parent_idx == result.solved_meta.parent_idx &&
             candidate.route_packed == result.solved_meta.route_packed &&
             candidate.hash == result.solved_meta.hash &&
             candidate_suffix_id == result.solved_suffix_id &&
             peer < best_owner);
        if (better) {
            best_found = true;
            best_total_depth = candidate_total_depth;
            best_owner = peer;
            result.has_solution = true;
            result.controller = 0;
            result.solved_depth = candidate_depth;
            result.solved_suffix_id = candidate_suffix_id;
            result.solved_meta = candidate;
        }
    }
    if (!result.has_solution) {
        return result;
    }
    if (result.solved_depth == 0U) {
        throw std::runtime_error("distributed solved depth must be positive");
    }
    result.controller_rank = rank == result.controller;
    if (result.controller_rank) {
        result.solution.moves.resize(result.solved_depth);
        result.solution.parent_indices.resize(result.solved_depth);
    }

    HistoryEntry cursor{result.solved_meta.parent_idx, result.solved_meta.route_packed, 0U};
    for (std::uint32_t depth = result.solved_depth; depth > 0; --depth) {
        const std::uint32_t out = depth - 1U;
        if (result.controller_rank) {
            result.solution.moves[out] = unpack_move(cursor.route_packed);
            result.solution.parent_indices[out] = cursor.parent_idx;
        }
        if (out == 0U) {
            break;
        }

        const std::uint32_t target_rank = unpack_source_rank(cursor.route_packed);
        if (target_rank >= world_size) {
            throw std::runtime_error("distributed history source rank exceeds WORLD_SIZE");
        }
        std::array<std::uint64_t, query_words> query{
            1ULL,
            static_cast<std::uint64_t>(target_rank),
            static_cast<std::uint64_t>(out - 1U),
            cursor.parent_idx};
        if (result.controller_rank) {
            BEAM_CUDA_CHECK(cudaMemcpyAsync(
                query_device,
                query.data(),
                query_words * sizeof(std::uint64_t),
                cudaMemcpyHostToDevice,
                streams.stream5));
        }
        require_nccl(ncclBroadcast(
            query_device,
            query_device,
            query_words,
            ncclUint64,
            static_cast<int>(result.controller),
            comm,
            streams.stream5), "ncclBroadcast history query");
        BEAM_CUDA_CHECK(cudaMemcpyAsync(
            query.data(),
            query_device,
            query_words * sizeof(std::uint64_t),
            cudaMemcpyDeviceToHost,
            streams.stream5));
        BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));

        const std::uint32_t query_target = static_cast<std::uint32_t>(query[1]);
        if (query_target >= world_size) {
            throw std::runtime_error("distributed history query rank exceeds WORLD_SIZE");
        }
        if (rank == query_target) {
            const HistoryEntry entry =
                history.read_entry(static_cast<std::uint32_t>(query[2]), query[3]);
            const std::array<std::uint64_t, response_words> response{
                entry.parent_idx,
                static_cast<std::uint64_t>(entry.route_packed)};
            BEAM_CUDA_CHECK(cudaMemcpyAsync(
                response_device,
                response.data(),
                response_words * sizeof(std::uint64_t),
                cudaMemcpyHostToDevice,
                streams.stream5));
        }
        require_nccl(ncclBroadcast(
            response_device,
            response_device,
            response_words,
            ncclUint64,
            static_cast<int>(query_target),
            comm,
            streams.stream5), "ncclBroadcast history response");
        std::array<std::uint64_t, response_words> response{};
        BEAM_CUDA_CHECK(cudaMemcpyAsync(
            response.data(),
            response_device,
            response_words * sizeof(std::uint64_t),
            cudaMemcpyDeviceToHost,
            streams.stream5));
        BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));
        cursor.parent_idx = response[0];
        cursor.route_packed = static_cast<std::uint32_t>(response[1]);
    }
    if (result.controller_rank) {
        append_solution_suffixes(
            result.solution,
            stream2_suffix,
            result.solved_suffix_id,
            solved_neighborhood,
            result.solved_meta.hash);
    }
    return result;
}

void write_solution_artifacts(
    std::uint64_t puzzle_id,
    std::uint32_t depth_limit,
    std::uint64_t beam,
    const ReconstructedSolution& solution,
    const std::vector<std::string>& move_names,
    const State128& final_state,
    bool valid,
    const CpuCandidateHistory& history,
    const SolvedSnapshot& solved) {
    if (!valid) {
        throw std::runtime_error("CPU solution validation failed: refusing to publish invalid solution");
    }
    std::filesystem::create_directories("test_results");
    const std::string path_text = moves_to_path_text(solution.moves, move_names);
    const std::string state_text = state_to_text(final_state);
    const std::filesystem::path solution_log =
        std::filesystem::path("test_results") /
        ("solution_p" + std::to_string(puzzle_id) +
         "_d" + std::to_string(depth_limit) +
         "_b" + std::to_string(beam) +
         "_" + timestamp_id() + ".log");
    std::ofstream log(solution_log);
    if (!log) {
        throw std::runtime_error("cannot open solution log for write: " + solution_log.string());
    }
    log << "solution_found=1\n";
    log << "solution_valid=" << (valid ? 1 : 0) << "\n";
    log << "solution_depth=" << solution.moves.size() << "\n";
    log << "solution_path=" << path_text << "\n";
    log << "solution_state=\"" << state_text << "\"\n";
    log << "history_mode=" << history_mode_name(history.mode) << "\n";
    log << "history_dir=" << history.dir.string() << "\n";
    log << "history_depth_count=" << history.depth_counts.size() << "\n";
    log << "history_bytes_received=" << history.bytes_received << "\n";
    log << "history_bytes_stored=" << history.bytes_stored << "\n";
    log << "history_bytes_stored_ram=" << history.bytes_stored_ram << "\n";
    log << "history_bytes_stored_disk=" << history.bytes_stored_disk << "\n";
    log << "history_bytes_pruned=" << history.bytes_pruned << "\n";
    log << "solved_count=" << solved.count << "\n";
    log << "solved_overflow=" << solved.overflow << "\n";
    log.flush();
    if (!log) throw std::runtime_error("cannot write solution log: " + solution_log.string());

    std::ofstream submit("submit.csv");
    if (!submit) {
        throw std::runtime_error("cannot open submit.csv for write");
    }
    submit << "initial_state_id,path\n";
    submit << puzzle_id << "," << path_text << "\n";
    submit.flush();
    if (!submit) throw std::runtime_error("cannot write submit.csv");

    const std::filesystem::path submit_copy =
        std::filesystem::path("test_results") /
        ("submit_p" + std::to_string(puzzle_id) +
         "_d" + std::to_string(depth_limit) +
         "_b" + std::to_string(beam) + ".csv");
    std::ofstream submit_copy_stream(submit_copy);
    if (!submit_copy_stream) {
        throw std::runtime_error("cannot open test_results submit copy for write: " + submit_copy.string());
    }
    submit_copy_stream << "initial_state_id,path\n";
    submit_copy_stream << puzzle_id << "," << path_text << "\n";
    submit_copy_stream.flush();
    if (!submit_copy_stream) throw std::runtime_error("cannot write test_results submit copy");

    const std::filesystem::path path_copy =
        std::filesystem::path("test_results") /
        ("solution_path_p" + std::to_string(puzzle_id) +
         "_d" + std::to_string(depth_limit) +
         "_b" + std::to_string(beam) + ".csv");
    std::ofstream submit_path_copy(path_copy);
    if (!submit_path_copy) {
        throw std::runtime_error("cannot open solution path copy for write: " + path_copy.string());
    }
    submit_path_copy << "initial_state_id,path\n";
    submit_path_copy << puzzle_id << "," << path_text << "\n";
    submit_path_copy.flush();
    if (!submit_path_copy) throw std::runtime_error("cannot write solution path copy");

#if BEAM_ENABLE_DEBUG_LOGS
    std::cout << "solution_log=" << solution_log.string() << "\n";
    std::cout << "submit_csv=submit.csv\n";
    std::cout << "submit_path_copy=" << submit_copy.string() << "\n";
    std::cout << "solution_path_copy=" << path_copy.string() << "\n";
    std::cout << "solution_found=1\n";
    std::cout << "solution_valid=" << (valid ? 1 : 0) << "\n";
    std::cout << "solution_depth=" << solution.moves.size() << "\n";
    std::cout << "solution_path=" << path_text << "\n";
    std::cout << "solution_state=\"" << state_text << "\"\n";
#endif
}

#if BEAM_DEBUG_INFERENCE_TRACE
std::vector<half> stream1_reference_linear(
    const std::vector<half>& input,
    const half* weight,
    std::uint32_t input_cols,
    std::uint32_t output_cols) {
    std::vector<half> output(output_cols);
    for (std::uint32_t out = 0; out < output_cols; ++out) {
        float acc = 0.0f;
        for (std::uint32_t in = 0; in < input_cols; ++in) {
            acc += __half2float(input[in]) * __half2float(weight[in * output_cols + out]);
        }
        output[out] = __float2half(acc);
    }
    return output;
}

void stream1_reference_bias_relu(std::vector<half>& values, const half* bias) {
    for (std::uint32_t i = 0; i < values.size(); ++i) {
        const float x = __half2float(values[i]) + __half2float(bias[i]);
        values[i] = __float2half(x > 0.0f ? x : 0.0f);
    }
}

void stream1_reference_residual_add_bias_relu(
    std::vector<half>& values,
    const std::vector<half>& residual,
    const half* bias) {
    for (std::uint32_t i = 0; i < values.size(); ++i) {
        const float x = __half2float(values[i]) + __half2float(residual[i]) + __half2float(bias[i]);
        values[i] = __float2half(x > 0.0f ? x : 0.0f);
    }
}

std::array<std::uint32_t, MOVE_COUNT> stream1_reference_score_keys(
    const State128& state,
    const stream1_weights::HostWeightBytes& weights) {
    const Stream1ModelConfig& model = weights.model;
    const half* input_weight = stream1_weights::weight_half_data(weights.input_weight);
    const half* input_bias = stream1_weights::weight_half_data(weights.input_bias);
    const half* hidden_weight = stream1_weights::weight_half_data(weights.hidden_weight);
    const half* hidden_bias = stream1_weights::weight_half_data(weights.hidden_bias);
    const half* output_weight = stream1_weights::weight_half_data(weights.output_weight);
    const half* output_bias = stream1_weights::weight_half_data(weights.output_bias);

    std::vector<half> hidden1(model.hidden1);
    for (std::uint32_t h = 0; h < model.hidden1; ++h) {
        float acc = __half2float(input_bias[h]);
        for (std::uint32_t p = 0; p < model.state_len; ++p) {
            const std::uint32_t value = static_cast<std::uint32_t>(state.v[p]);
            const std::uint32_t idx = (p * model.num_classes + value) * model.hidden1 + h;
            acc += __half2float(input_weight[idx]);
        }
        hidden1[h] = __float2half(acc > 0.0f ? acc : 0.0f);
    }

    std::vector<half> hidden2 =
        stream1_reference_linear(hidden1, hidden_weight, model.hidden1, model.hidden2);
    stream1_reference_bias_relu(hidden2, hidden_bias);

    std::vector<half> residual = hidden2;
    for (std::uint32_t block = 0; block < model.residual_count; ++block) {
        const half* fc1_weight = stream1_weights::weight_half_data(weights.residual_fc1_weight[block]);
        const half* fc1_bias = stream1_weights::weight_half_data(weights.residual_fc1_bias[block]);
        const half* fc2_weight = stream1_weights::weight_half_data(weights.residual_fc2_weight[block]);
        const half* fc2_bias = stream1_weights::weight_half_data(weights.residual_fc2_bias[block]);
        std::vector<half> tmp =
            stream1_reference_linear(residual, fc1_weight, model.hidden2, model.hidden2);
        stream1_reference_bias_relu(tmp, fc1_bias);
        tmp = stream1_reference_linear(tmp, fc2_weight, model.hidden2, model.hidden2);
        stream1_reference_residual_add_bias_relu(tmp, residual, fc2_bias);
        residual = std::move(tmp);
    }

    const std::vector<half> output =
        stream1_reference_linear(residual, output_weight, model.hidden2, MOVE_COUNT);
    std::array<std::uint32_t, MOVE_COUNT> score_keys{};
    for (std::uint32_t move = 0; move < MOVE_COUNT; ++move) {
        const float q = __half2float(output[move]) + __half2float(output_bias[move]);
        score_keys[move] = q_to_score_key(q);
    }
    return score_keys;
}

std::array<std::uint32_t, MOVE_COUNT> score_ranks(const std::array<std::uint32_t, MOVE_COUNT>& score_keys) {
    std::array<std::uint32_t, MOVE_COUNT> order{};
    std::array<std::uint32_t, MOVE_COUNT> ranks{};
    for (std::uint32_t move = 0; move < MOVE_COUNT; ++move) {
        order[move] = move;
    }
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (score_keys[a] != score_keys[b]) {
            return score_keys[a] < score_keys[b];
        }
        return a < b;
    });
    for (std::uint32_t rank = 0; rank < MOVE_COUNT; ++rank) {
        ranks[order[rank]] = rank + 1U;
    }
    return ranks;
}

void log_stream1_move_score_comparison(
    std::uint64_t puzzle_id,
    std::uint32_t depth,
    const TrackedSolutionPrefix& tracked,
    const GeneratedTrackResult& generated,
    const stream1_weights::HostWeightBytes& weights,
    const std::vector<std::string>& move_names) {
    if (!tracked.enabled || depth >= tracked.moves.size()) {
        return;
    }
    if (weights.model.output_dim != MOVE_COUNT) {
        std::cout << "track_solution_move_score_summary"
                  << " puzzle_id=" << puzzle_id
                  << " depth=" << depth
                  << " prefix_len=" << depth + 1U
                  << " available=0"
                  << " reason=stream1_reference_requires_output_dim_24\n";
        return;
    }
    if (!generated.found || !generated.parent_state_copied || !generated.all_move_scores_copied) {
        std::cout << "track_solution_move_score_summary"
                  << " puzzle_id=" << puzzle_id
                  << " depth=" << depth
                  << " prefix_len=" << depth + 1U
                  << " expected_move=" << move_names[tracked.moves[depth]]
                  << " available=0\n";
        return;
    }
    const std::array<std::uint32_t, MOVE_COUNT> ref_scores =
        stream1_reference_score_keys(generated.parent_state, weights);
    const std::array<std::uint32_t, MOVE_COUNT> cuda_ranks =
        score_ranks(generated.move_score_keys);
    const std::array<std::uint32_t, MOVE_COUNT> ref_ranks = score_ranks(ref_scores);
    const std::uint32_t expected_move = tracked.moves[depth];
    std::uint32_t best_cuda_move = 0;
    std::uint32_t best_ref_move = 0;
    for (std::uint32_t move = 1; move < MOVE_COUNT; ++move) {
        if (generated.move_score_keys[move] < generated.move_score_keys[best_cuda_move]) {
            best_cuda_move = move;
        }
        if (ref_scores[move] < ref_scores[best_ref_move]) {
            best_ref_move = move;
        }
    }
    std::cout << "track_solution_move_score_summary"
              << " puzzle_id=" << puzzle_id
              << " depth=" << depth
              << " prefix_len=" << depth + 1U
              << " expected_move=" << move_names[expected_move]
              << " expected_move_idx=" << expected_move
              << " cuda_expected_rank=" << cuda_ranks[expected_move]
              << " ref_expected_rank=" << ref_ranks[expected_move]
              << " cuda_expected_score_key=" << generated.move_score_keys[expected_move]
              << " ref_expected_score_key=" << ref_scores[expected_move]
              << " best_cuda_move=" << move_names[best_cuda_move]
              << " best_cuda_move_idx=" << best_cuda_move
              << " best_cuda_score_key=" << generated.move_score_keys[best_cuda_move]
              << " best_ref_move=" << move_names[best_ref_move]
              << " best_ref_move_idx=" << best_ref_move
              << " best_ref_score_key=" << ref_scores[best_ref_move]
              << "\n";
    for (std::uint32_t move = 0; move < MOVE_COUNT; ++move) {
        const std::int64_t score_delta =
            static_cast<std::int64_t>(generated.move_score_keys[move]) -
            static_cast<std::int64_t>(ref_scores[move]);
        const std::int64_t rank_delta =
            static_cast<std::int64_t>(cuda_ranks[move]) -
            static_cast<std::int64_t>(ref_ranks[move]);
        std::cout << "track_solution_move_score"
                  << " puzzle_id=" << puzzle_id
                  << " depth=" << depth
                  << " prefix_len=" << depth + 1U
                  << " move=" << move
                  << " move_name=" << move_names[move]
                  << " expected=" << (move == expected_move ? 1 : 0)
                  << " cuda_score_key=" << generated.move_score_keys[move]
                  << " cuda_q=" << (static_cast<double>(generated.move_score_keys[move]) / SCORE_SCALE)
                  << " cuda_rank=" << cuda_ranks[move]
                  << " ref_score_key=" << ref_scores[move]
                  << " ref_q=" << (static_cast<double>(ref_scores[move]) / SCORE_SCALE)
                  << " ref_rank=" << ref_ranks[move]
                  << " score_delta=" << score_delta
                  << " rank_delta=" << rank_delta
                  << "\n";
    }
}
#endif

void require_aligned(const void* ptr, std::uintptr_t alignment, const char* name) {
    if (reinterpret_cast<std::uintptr_t>(ptr) % alignment != 0) {
        throw std::runtime_error(std::string("device pointer alignment failed: ") + name);
    }
}

void require_nccl(ncclResult_t status, const char* op) {
    if (status != ncclSuccess) {
        throw std::runtime_error(std::string(op) + ": " + ncclGetErrorString(status));
    }
}

struct NcclRuntime {
    ncclComm_t comm = nullptr;

    NcclRuntime() = default;
    NcclRuntime(const NcclRuntime&) = delete;
    NcclRuntime& operator=(const NcclRuntime&) = delete;

    NcclRuntime(NcclRuntime&& other) noexcept : comm(other.comm) {
        other.comm = nullptr;
    }

    NcclRuntime& operator=(NcclRuntime&& other) noexcept {
        if (this != &other) {
            if (comm != nullptr) {
                ncclCommDestroy(comm);
            }
            comm = other.comm;
            other.comm = nullptr;
        }
        return *this;
    }

    void abort() noexcept {
        if (comm != nullptr) {
            ncclCommAbort(comm);
            comm = nullptr;
        }
    }

    ~NcclRuntime() {
        if (std::uncaught_exceptions() > 0) abort();
        else if (comm != nullptr) ncclCommDestroy(comm);
    }
};

std::string nccl_session_token() {
    const char* explicit_token = std::getenv("BEAM_NCCL_RUN_ID");
    const char* elastic_token = std::getenv("TORCHELASTIC_RUN_ID");
    const std::string token = explicit_token && *explicit_token ? explicit_token :
        (elastic_token && *elastic_token ? elastic_token : "");
    if (token.empty() || token == "none" || token.size() > 4096 ||
        token.find_first_of("\r\n") != std::string::npos) {
        throw std::invalid_argument("multi-rank NCCL requires a unique shared BEAM_NCCL_RUN_ID or TORCHELASTIC_RUN_ID");
    }
    const char* restart = std::getenv("TORCHELASTIC_RESTART_COUNT");
    const std::string restart_token = restart && *restart ? restart : "0";
    if (restart_token.find_first_not_of("0123456789") != std::string::npos || restart_token.size() > 20) {
        throw std::invalid_argument("invalid TORCHELASTIC_RESTART_COUNT for NCCL rendezvous");
    }
    return "beam_nccl_v1 " + std::to_string(token.size()) + ":" + token + ":" + restart_token;
}

ncclUniqueId read_nccl_id_file(const std::filesystem::path& path, const std::string& session) {
    ncclUniqueId id{};
    const auto timeout = env_u32("BEAM_NCCL_RENDEZVOUS_TIMEOUT_SECONDS", 60);
    if (!timeout) throw std::invalid_argument("NCCL rendezvous timeout must be positive");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout);
    while (std::chrono::steady_clock::now() < deadline) {
        std::ifstream in(path, std::ios::binary);
        if (in) {
            std::string header;
            std::getline(in, header);
            if (header == session) in.read(reinterpret_cast<char*>(&id), sizeof(id));
            if (header == session && in.gcount() == static_cast<std::streamsize>(sizeof(id)) &&
                in.peek() == std::char_traits<char>::eof()) {
                return id;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    throw std::runtime_error("timed out waiting for NCCL rendezvous file: " + path.string());
}

NcclRuntime create_nccl_runtime(std::uint32_t world_size, std::uint32_t rank) {
    NcclRuntime runtime;
    if (world_size == 1U) {
        return runtime;
    }
    const std::filesystem::path id_path = env_path("BEAM_NCCL_ID_FILE", "/tmp/beam_solver_nccl_id.bin");
    const std::string session = nccl_session_token();
    ncclUniqueId id{};
    if (rank == 0U) {
        require_nccl(ncclGetUniqueId(&id), "ncclGetUniqueId");
        const std::filesystem::path tmp_path = id_path.string() + ".tmp";
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("failed to open NCCL rendezvous temp file: " + tmp_path.string());
            }
            out << session << '\n';
            out.write(reinterpret_cast<const char*>(&id), sizeof(id));
            out.flush();
            if (!out) throw std::runtime_error("failed to write NCCL rendezvous file: " + tmp_path.string());
        }
        std::filesystem::rename(tmp_path, id_path);
    } else {
        id = read_nccl_id_file(id_path, session);
    }
    require_nccl(
        ncclCommInitRank(&runtime.comm, static_cast<int>(world_size), id, static_cast<int>(rank)),
        "ncclCommInitRank");
    return runtime;
}

// An allocation failure in the vote itself cannot be a vote against K.
// Reserve one sender and one packet per rank before measuring free VRAM.
// The synchronous D2H below retires the exchange before the next use.
template<std::size_t RowBytes>
class ClusterVotes {
    NcclRuntime& owner;
    const std::uint32_t world;
    std::uint64_t* scratch = nullptr;

public:
    ClusterVotes(NcclRuntime& runtime, std::uint32_t size) : owner(runtime), world(size) {
        if (world <= 1U) return;
        const auto packets = static_cast<std::uint64_t>(world) + 1U;
        if (packets > std::numeric_limits<std::size_t>::max() / RowBytes)
            throw std::overflow_error("cluster admission buffer size overflow");
        BEAM_CUDA_CHECK(cudaMalloc(&scratch, static_cast<std::size_t>(packets) * RowBytes));
    }
    ClusterVotes(const ClusterVotes&) = delete;
    ClusterVotes& operator=(const ClusterVotes&) = delete;
    ~ClusterVotes() {
        if (std::uncaught_exceptions() > 0) owner.abort();
        if (scratch) cudaFree(scratch);
    }

    template<std::size_t N>
    std::vector<std::array<std::uint64_t, N>> gather(
        const std::array<std::uint64_t, N>& local,
        std::uint32_t open_peer_channels_for = UINT32_MAX) const {
        static_assert(sizeof(local) == N * sizeof(std::uint64_t) && sizeof(local) <= RowBytes,
                      "include this packet in the cluster admission reservation");
        if (world <= 1U) return {local};
        const auto comm = owner.comm;
        try {
            std::vector<std::array<std::uint64_t, N>> rows(world);
            BEAM_CUDA_CHECK(cudaMemcpy(scratch, local.data(), sizeof(local), cudaMemcpyHostToDevice));
            if (open_peer_channels_for < world) {
                // Send the initial placement/ABI agreement over the same peer
                // links that exchange counts in the first search round. Connect
                // them before the free-memory snapshot, not at a full frontier.
                require_nccl(ncclGroupStart(), "ncclGroupStart placement");
                ncclResult_t status = ncclSuccess;
                for (std::uint32_t peer=0; peer<world && status==ncclSuccess; ++peer) {
                    if (peer == open_peer_channels_for) continue;
                    status = ncclSend(scratch, N, ncclUint64, peer, comm, nullptr);
                    if (status == ncclSuccess)
                        status = ncclRecv(scratch + N * (1U + peer), N, ncclUint64, peer, comm, nullptr);
                }
                const auto end = ncclGroupEnd();
                require_nccl(status, "placement peer negotiation");
                require_nccl(end, "ncclGroupEnd placement");
                // Depth zero and a previously empty rank must not be the first
                // users of reduction channels after the arena has filled VRAM.
                require_nccl(ncclAllReduce(scratch, scratch + N * (1U + open_peer_channels_for),
                                           1, ncclUint64, ncclMax, comm, nullptr),
                             "ncclAllReduce placement");
                BEAM_CUDA_CHECK(cudaMemcpy(scratch + N * (1U + open_peer_channels_for),
                                           scratch, sizeof(local), cudaMemcpyDeviceToDevice));
            } else {
                require_nccl(ncclAllGather(scratch, scratch + N, N, ncclUint64, comm, nullptr),
                             "ncclAllGather cluster admission");
            }
            BEAM_CUDA_CHECK(cudaMemcpy(rows.data(), scratch + N, rows.size() * sizeof(local), cudaMemcpyDeviceToHost));
            return rows;
        } catch (...) {
            // A peer may already be waiting. Abort before any CUDA cleanup
            // or caller can enter the next vote with another packet type.
            owner.abort();
            throw;
        }
    }
};

// Only emitted after the whole cohort has voted on a disposable upload.
// A raw DeviceCapacityError outside that upload is an infrastructure error.
struct RejectedSetup : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A deployment can supply its physical host identity even when ranks
// have different hostnames or kernel boot IDs (for example in guests).
constexpr std::uint64_t unknown_final_node =
    static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1U;

std::uint64_t read_final_node_id() {
    const char* text = std::getenv("BEAM_FINAL_PHYSICAL_NODE_ID");
    if (text == nullptr || *text == '\0') return unknown_final_node;
    std::uint64_t value = 0;
    for (; *text != '\0'; ++text) {
        if (*text < '0' || *text > '9') return unknown_final_node;
        value = value * 10U + static_cast<unsigned>(*text - '0');
        if (value >= unknown_final_node) return unknown_final_node;
    }
    return value;
}

// Report an empty inventory on an unavailable optional query. Everyone
// still enters exactly the same agreement before starting the search.
std::vector<distributed::locality::Device> visible_cuda_devices() {
    using Device = distributed::locality::Device;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
    }
    std::vector<Device> devices(n);
    for (int i = 0; i < n; ++i) {
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, i) != cudaSuccess) {
            (void)cudaGetLastError();
            return {};
        }
        static_assert(sizeof(Device) == sizeof(properties.uuid.bytes));
        std::memcpy(devices[i].data(), properties.uuid.bytes, sizeof(Device));
    }
    return devices;
}

std::uint32_t propagate_stop_flag(
    StaticDeviceMemory& memory,
    DispatcherStreams& streams,
    ncclComm_t comm,
    std::uint32_t world_size) {
    if (world_size == 1U) {
        std::uint32_t stop_value = 0;
        BEAM_CUDA_CHECK(cudaMemcpy(&stop_value, memory.stop_flag, sizeof(stop_value), cudaMemcpyDeviceToHost));
        return stop_value;
    }
    require_nccl(
        ncclAllReduce(
            memory.stop_flag,
            memory.global_stop_flag,
            1,
            ncclUint32,
            ncclMax,
            comm,
            streams.stream5),
        "ncclAllReduce stop flag");
    BEAM_CUDA_CHECK(cudaMemcpyAsync(
        memory.stop_flag,
        memory.global_stop_flag,
        sizeof(std::uint32_t),
        cudaMemcpyDeviceToDevice,
        streams.stream5));
    BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));
    std::uint32_t stop_value = 0;
    BEAM_CUDA_CHECK(cudaMemcpy(&stop_value, memory.stop_flag, sizeof(stop_value), cudaMemcpyDeviceToHost));
    return stop_value;
}

std::uint32_t propagate_host_stop_value(
    std::uint32_t local_value,
    StaticDeviceMemory& memory,
    DispatcherStreams& streams,
    ncclComm_t comm,
    std::uint32_t world_size) {
    BEAM_CUDA_CHECK(cudaMemcpy(
        memory.stop_flag,
        &local_value,
        sizeof(local_value),
        cudaMemcpyHostToDevice));
    return propagate_stop_flag(memory, streams, comm, world_size);
}

std::uint64_t synchronize_rank0_accepted_count(
    std::uint64_t rank0_count,
    StaticDeviceMemory& memory,
    DispatcherStreams& streams,
    ncclComm_t comm,
    std::uint32_t world_size,
    std::uint32_t rank) {
    if (world_size <= 1U) {
        return rank0_count;
    }
    if (memory.final.post_depth_scratch == nullptr) {
        throw std::runtime_error("solve bucket accepted-count broadcast scratch is unavailable");
    }
    std::uint64_t synchronized_count = rank == 0U ? rank0_count : 0ULL;
    std::uint64_t* scratch = memory.final.post_depth_scratch;
    BEAM_CUDA_CHECK(cudaMemcpyAsync(
        scratch,
        &synchronized_count,
        sizeof(synchronized_count),
        cudaMemcpyHostToDevice,
        streams.stream5));
    require_nccl(ncclBroadcast(
        scratch,
        scratch,
        1,
        ncclUint64,
        0,
        comm,
        streams.stream5), "ncclBroadcast solve bucket accepted count");
    BEAM_CUDA_CHECK(cudaMemcpyAsync(
        &synchronized_count,
        scratch,
        sizeof(synchronized_count),
        cudaMemcpyDeviceToHost,
        streams.stream5));
    BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));
    return synchronized_count;
}
void reset_static_memory_for_task(
    const StaticMemoryPlan& plan,
    StaticDeviceMemory& memory,
    const State128& host_initial,
    State128* central_state,
    const State128& host_target,
    std::uint32_t rank) {
    BEAM_CUDA_CHECK(cudaMemset(memory.allocation, 0, memory.allocation_bytes));
    // The arena clear seeds logical slot zero with physical slot zero.
    memory.frontier_slots_initialized = false;
    BEAM_CUDA_CHECK(cudaMemset(memory.current_frontier_states, 0, plan.current_frontier_bytes));
    if (rank == 0U) {
        BEAM_CUDA_CHECK(cudaMemcpy(
            memory.current_frontier_states,
            &host_initial,
            sizeof(State128),
            cudaMemcpyHostToDevice));
    }
    BEAM_CUDA_CHECK(cudaMemcpy(central_state, &host_target, sizeof(State128), cudaMemcpyHostToDevice));
    BEAM_CUDA_CHECK(cudaMemset(memory.streams.current_threshold, 0xff, 2ULL * sizeof(std::uint32_t)));
    BEAM_CUDA_CHECK(cudaMemset(memory.streams.threshold_initialized, 0, 2ULL * sizeof(std::uint32_t)));
    BEAM_CUDA_CHECK(cudaMemset(memory.streams.current_threshold_active_index, 0, sizeof(std::uint32_t)));
    BEAM_CUDA_CHECK(cudaMemset(memory.streams.threshold_request_local, 0, sizeof(std::uint32_t)));
    BEAM_CUDA_CHECK(cudaMemset(memory.streams.threshold_request_global, 0, sizeof(std::uint32_t)));
    BEAM_CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace

#include "resident_search.hpp"
#include "../native/scope_exit.hpp"

void beam_engine_layout(beam_layout_v1& layout) {
    layout = {BEAM_NATIVE_ABI_VERSION, sizeof(layout), STATE_LEN, STATE_STORAGE_LEN,
        STATE_ALIGNMENT, MOVE_COUNT, sizeof(CandidateMeta), alignof(CandidateMeta),
        sizeof(Hash128), alignof(Hash128)};
}

int run_production_runner(int argc, char** argv) {
    if(argc==2 && std::string(argv[1])=="--resident-protocol-info") {
        std::cout << "{\"protocol\":\"resident-search-v1\"}\n";
        return 0;
    }
    if(argc>=2 && std::string(argv[1])=="--validate-stream1-scores")
        return beam::score_mode::run_production_score_mode(argc,argv);
    if (argc == 2 && std::string(argv[1]) == "--runtime-library-info") {
#if defined(__linux__)
        int version = 0;
        Dl_info library{};
        if (ncclGetVersion(&version) != ncclSuccess ||
            dladdr(reinterpret_cast<const void*>(&ncclGetVersion), &library) == 0 ||
            library.dli_fname == nullptr) {
            std::cerr << "cannot observe loaded NCCL library\n";
            return 2;
        }
        std::error_code error;
        const auto path = std::filesystem::canonical(library.dli_fname, error).string();
        if (error || path.find_first_of("\n\r\t") != std::string::npos) {
            std::cerr << "cannot canonicalize loaded NCCL library path\n";
            return 2;
        }
        std::cout << "{\"schema_version\":1,\"nccl_version\":" << version
                  << ",\"nccl_library_path\":" << std::quoted(path)
                  << ",\"communicator_initialized\":false}\n";
        return 0;
#else
        std::cerr << "runtime library observation requires Linux\n";
        return 2;
#endif
    }
    if (argc == 2 && std::string(argv[1]) == "--build-info") {
#ifndef BEAM_BUILD_CUDA_ARCHES
#define BEAM_BUILD_CUDA_ARCHES "unknown"
#endif
        std::cout << "{\"schema_version\":1,\"state_len\":" << STATE_LEN
                  << ",\"state_storage_len\":" << STATE_STORAGE_LEN
                  << ",\"move_count\":" << MOVE_COUNT
                  << ",\"candidate_meta_bytes\":" << sizeof(CandidateMeta)
                  << ",\"debug_stream_timing\":" << (BEAM_DEBUG_STREAM_TIMING ? "true" : "false")
                  << ",\"depth_logs_enabled\":" << (BEAM_ENABLE_DEPTH_LOGS ? "true" : "false")
                  << ",\"debug_enabled\":" << (BEAM_ENABLE_DEBUG ? "true" : "false")
                  << ",\"cuda_architectures\":\"" << BEAM_BUILD_CUDA_ARCHES << "\"}\n";
        return 0;
    }
    if (argc != 4 && argc != 6) {
        std::cerr << "usage: production_runner <puzzle_id> <depth> <beam|max> [world_size global_rank]\n";
        return 2;
    }
    const std::uint64_t cli_puzzle_id = parse_u64(argv[1], "puzzle_id");
    const std::uint32_t cli_depth_limit = beam::input::parse_u32(argv[2], "depth");
    const bool automatic_width = std::string(argv[3]) == "max";
    const std::uint64_t beam = automatic_width ? 0ULL : parse_u64(argv[3], "beam");
    const std::uint32_t world_size_arg = argc == 6 ? beam::input::parse_u32(argv[4], "world_size") : 1U;
    const std::uint32_t rank_arg = argc == 6 ? beam::input::parse_u32(argv[5], "global_rank") : 0U;
    const std::uint32_t world_size = env_or_default_u32("WORLD_SIZE", world_size_arg);
    const std::uint32_t rank = env_or_default_u32("RANK", rank_arg);
    const distributed::Rank placement(world_size, rank,
        env_or_default_u32("LOCAL_WORLD_SIZE", world_size), env_or_default_u32("LOCAL_RANK", rank));
    if (placement.local_world_size < world_size && !env_present("BEAM_NCCL_ID_FILE"))
        throw std::invalid_argument("multi-node NCCL requires BEAM_NCCL_ID_FILE on the shared filesystem");
    std::cout << std::unitbuf;

    const host_memory::Inputs host_inputs{
        env_path("BEAM_HOST_MEMINFO_PATH", "/proc/meminfo"),
        env_path("BEAM_HOST_CGROUP_ROOT", "/sys/fs/cgroup"),
        env_path("BEAM_HOST_CGROUP_MEMBERSHIP", "/proc/self/cgroup"),
        env_u64("BEAM_HOST_RAM_CAP_BYTES", UINT64_MAX)};
    if (!host_inputs.cap) throw std::invalid_argument("BEAM_HOST_RAM_CAP_BYTES must be positive");
    const auto native_headroom = env_u64("BEAM_HOST_RAM_HEADROOM_BYTES", 0);
    const auto native_history_ram = env_u64("BEAM_HISTORY_RAM_BYTES", 0);
    // Keep explicit caller reservations. The size-dependent demand follows
    // the model, CUDA and NCCL setup and the agreed copy format.
    if (native_headroom)
        for (const auto& limit : host_inputs.snapshot())
            host_memory::require_budget(limit.remaining, 0, native_headroom);

    const std::filesystem::path generator_path =
        required_env_path("BEAM_GENERATOR_PATH");
    const std::filesystem::path puzzle_info_path =
        env_path("BEAM_PUZZLE_INFO_JSON", "data/puzzle_info.json");
    const std::filesystem::path test_csv_path =
        env_path("BEAM_TEST_CSV", "data/test.csv");
    const auto host_moves = load_p900_moves(generator_path);
    const auto& host_generators = host_moves.data;
    const auto& host_move_names = host_moves.names;
    const State128 host_central = load_central_state(puzzle_info_path);
    const auto* control = beam::native::current_control();
    const bool bound_session = control && !control->expected_graph_hash.empty();
    const auto loaded_graph_hash = (bound_session || world_size > 1U) ?
        beam::input::loaded_permutation_graph_sha256(host_central, host_generators) : std::string{};
    if (bound_session && loaded_graph_hash != control->expected_graph_hash)
        throw std::runtime_error("native loaded graph hash mismatch");
    const bool repair_resident_mode = env_present("BEAM_REPAIR_SOLUTIONS_CSV");
    if (bound_session && repair_resident_mode)
        throw std::runtime_error("bound session cannot use repair mode");
    const bool solve_bucket_mode = env_bool("BEAM_SOLVE_BUCKET_MODE", false);
    const bool publish_rank_status = env_present("BEAM_RANK_STATUS_DIR");
    const auto benchmark_grow_steps = env_u32("BEAM_BENCHMARK_GROW_STEPS", 0);
    const auto grow_protocol = env_u32("BEAM_BENCHMARK_GROW_DEPTH_V2", 0);
    const bool grow_copy_only = grow_protocol == 1U;
    const bool isolated_growth = benchmark_grow_steps && !publish_rank_status && !env_present("BEAM_SESSION_DIR") &&
        !env_bool("BEAM_CALIBRATION_PLAN_SESSION", false) && !env_bool("BEAM_BENCHMARK_PLAN_ONLY", false) &&
        !env_bool("BEAM_CALIBRATION_COMPONENT_ONLY", false);
    const double beat_seconds = beam::calibration::beat_seconds(
        std::getenv("BEAM_BENCHMARK_BEAT_SECONDS"), isolated_growth);
    if (grow_protocol > 1U || (grow_copy_only && !isolated_growth))
        throw std::invalid_argument("BEAM_BENCHMARK_GROW_DEPTH_V2=1 requires an isolated natural calibration");
    if (publish_rank_status && (repair_resident_mode || solve_bucket_mode)) {
        throw std::invalid_argument("rank status currently supports single-puzzle first-solution mode only");
    }
    bool terminal_solution_found = false;
    std::uint32_t terminal_completed_depths = 0;
    const std::uint32_t solve_bucket_extra_depths =
        env_u32("BEAM_SOLVE_BUCKET_EXTRA_DEPTHS", 1U);
    const std::uint32_t solve_bucket_stop_depth =
        env_u32("BEAM_SOLVE_BUCKET_STOP_DEPTH", 0U);
    const std::uint64_t solve_bucket_max_solutions =
        env_u64("BEAM_SOLVE_BUCKET_MAX_SOLUTIONS", 0U);
    const std::uint32_t solve_bucket_known_length =
        env_u32("BEAM_SOLVE_BUCKET_KNOWN_LENGTH", 0U);
    const std::filesystem::path solve_bucket_result_path =
        env_path("BEAM_SOLVE_BUCKET_RESULT_TSV", "test_results/solve_bucket_solutions.tsv");
    State128 host_initial =
        repair_resident_mode ? host_central : load_initial_state_from_test_csv(test_csv_path, cli_puzzle_id);
    State128 host_target = host_central;
    const bool start_override_enabled = load_state_override(
        "BEAM_START_STATE_TEXT",
        "BEAM_START_STATE_FILE",
        host_initial,
        "start_state_override");
    const bool target_override_enabled = load_state_override(
        "BEAM_TARGET_STATE_TEXT",
        "BEAM_TARGET_STATE_FILE",
        host_target,
        "target_state_override");
    if (bound_session && !states_equal_storage(host_target, host_central))
        throw std::runtime_error("bound session target differs from central state");

    // Keep owned launch settings stable before weights/scratch/graphs are prepared.
    // Raw selector freezing is not a resolved SM/layout numerical admission gate.
    const auto transformer_launch_policies = capture_stream1_transformer_launch_policies();
    const char* stream1_executor_env = std::getenv("BEAM_STREAM1_EXECUTOR");
    const std::string stream1_executor =
        stream1_executor_env == nullptr || stream1_executor_env[0] == '\0'
            ? std::string("native_cuda_graph")
            : std::string(stream1_executor_env);
    const auto resolved_stream1_executor = resolve_stream1_executor(stream1_executor_env);
    const bool use_libtorch_stream1_executor = resolved_stream1_executor == Stream1Executor::LibTorchEager;
    const auto score_mode = scorer::mode(std::getenv("BEAM_STREAM1_MODE"));
    const bool stream1_uniform_score = score_mode == scorer::Mode::uniform;
    const bool plan_only = env_bool("BEAM_BENCHMARK_PLAN_ONLY", false);
    const bool component_only = env_bool("BEAM_CALIBRATION_COMPONENT_ONLY", false);
    const bool identify_scorer = world_size > 1U && !stream1_uniform_score && !plan_only &&
        !component_only && !env_bool("BEAM_CALIBRATION_PLAN_SESSION", false);
    const bool use_native_eager_stream1_executor =
        resolved_stream1_executor == Stream1Executor::NativeEager;
#if !BEAM_HAS_LIBTORCH_STREAM1
    if (use_libtorch_stream1_executor) {
        throw std::runtime_error("BEAM_STREAM1_EXECUTOR=libtorch_eager requires production_runner_libtorch_stream1 built with BEAM_ENABLE_LIBTORCH_STREAM1=ON");
    }
#endif
#if BEAM_DEBUG_INFERENCE_TRACE
    if (use_libtorch_stream1_executor) {
        throw std::runtime_error("BEAM_DEBUG_INFERENCE_TRACE is not implemented for LibTorch Stream1 executor");
    }
#endif

    const std::filesystem::path weight_dir = env_path("BEAM_WEIGHT_DIR", "stream1_weights");
    const auto blend_dir=env_path("BEAM_BLEND_DIR", "");
    const bool is_ensemble=!blend_dir.empty() && std::filesystem::exists(blend_dir/"ensemble.json");
    if ((std::getenv("BEAM_MLP_GRAPH_HASH") || std::getenv("BEAM_MLP_ARTIFACT_HASH")) &&
        (use_libtorch_stream1_executor || !blend_dir.empty()))
        throw std::runtime_error("MLP host binding is unavailable for LibTorch and ensemble execution");
    if (!blend_dir.empty() && !use_libtorch_stream1_executor)
        throw std::runtime_error("BEAM_BLEND_DIR requires LibTorch backbone with CUTLASS blend readout");
    stream1_weights::HostWeightBytes host_weights;
    Stream1ModelConfig stream1_manifest_only{};
    bool ensemble_cube=false;
    std::string ensemble_manifest, model_manifest;
    std::optional<bool> common_cutlass;
    if(is_ensemble) {
        ensemble_manifest=stream1_weights::read_text_exact(blend_dir/"ensemble.json");
        auto identity=nlohmann::json::parse(ensemble_manifest);
        const auto family=identity.at("models").at(0).at("family").get<std::string>();
        ensemble_cube=family=="cube444_mlp"||family=="cube444_transformer";
        std::cout<<"stream1_scorer=native_ensemble_fp16\n"
                 <<"stream1_readout=ensemble_accumulation_last_head_keys\n"
                 <<"stream1_ensemble_model_count="<<identity.at("models").size()<<"\n";
    }
    if(is_ensemble && !ensemble_cube) {
        stream1_manifest_only=stream1_weights::load_stream1_manifest(weight_dir);
        // The public ensemble output is always one key per ordered move,
        // including when the first member is a scalar child-distance model.
        stream1_manifest_only.output_dim=MOVE_COUNT;
    } else if (!blend_dir.empty()) {
        if(!is_ensemble) std::cout << "stream1_scorer=cube444_q_blend_fp16\n"
                  << "stream1_readout=cutlass_fused_blend_keys\n"
                  << "stream1_blend_weights=0.6,0.4\n";
        if(STATE_LEN!=96 || MOVE_COUNT!=24) throw std::runtime_error("blend requires Cube444 specialization");
        stream1_manifest_only.backend=STREAM1_BACKEND_PIECE_TRANSFORMER;
        stream1_manifest_only.state_len=96; stream1_manifest_only.num_classes=6;
        stream1_manifest_only.output_dim=24; stream1_manifest_only.num_pieces=56;
        stream1_manifest_only.max_piece_size=3; stream1_manifest_only.seq_len=57;
        stream1_manifest_only.d_model=256; stream1_manifest_only.nhead=8;
        stream1_manifest_only.head_dim=32; stream1_manifest_only.transformer_layers=4;
        stream1_manifest_only.ff_dim=1024; stream1_manifest_only.activation=STREAM1_ACTIVATION_RELU;
    } else if (use_libtorch_stream1_executor) {
        model_manifest = stream1_weights::read_text_exact(weight_dir / "manifest.json");
        stream1_manifest_only = stream1_weights::parse_stream1_manifest(model_manifest, weight_dir / "manifest.json");
    } else {
        host_weights = stream1_weights::load_stream1_weights(
            weight_dir, identify_scorer ? loaded_graph_hash : std::string{});
        if (!host_weights.verified_mlp_artifact.empty())
            std::cout << "BEAM_MLP_ARTIFACT_VERIFIED=" << host_weights.verified_mlp_artifact << std::endl;
    }
    const Stream1ModelConfig& stream1_model = use_libtorch_stream1_executor ? stream1_manifest_only : host_weights.model;
    beam::input::validate_state(host_initial, host_central, stream1_model.num_classes, "initial_state");
    beam::input::validate_state(host_target, host_central, stream1_model.num_classes, "target_state");
    std::map<std::uint64_t, State128> repair_initial_states;
    if (repair_resident_mode) {
        repair_initial_states = load_initial_states_from_test_csv(test_csv_path);
        for (const auto& entry : repair_initial_states) {
            beam::input::validate_state(entry.second, host_central, stream1_model.num_classes, "repair_initial_state");
        }
    }
    if (use_libtorch_stream1_executor) {
        if (stream1_model.output_dim != MOVE_COUNT && stream1_model.output_dim != 1) {
            throw std::runtime_error("BEAM_STREAM1_EXECUTOR=libtorch_eager requires scalar or MOVE_COUNT outputs");
        }
    }
    const bool manual_layout = env_present("BEAM_MANUAL_CONFIG") ||
        env_path("BEAM_RUNTIME_CONFIG_MODE", "auto") == "manual";
    const bool regular_root = !control && !repair_resident_mode && !manual_layout &&
        !env_bool("BEAM_CALIBRATION_PLAN_SESSION", false) &&
        !env_bool("BEAM_BENCHMARK_PLAN_ONLY", false) &&
        !env_bool("BEAM_CALIBRATION_COMPONENT_ONLY", false) &&
        !env_present("BEAM_BENCHMARK_FRONTIER_FILE") &&
        !benchmark_grow_steps;
    // A legacy standalone blend has its own benchmark-only protocol.
    // Installed scorers with compatible calibration already supply a peak.
    const bool cold_torch = regular_root && use_libtorch_stream1_executor &&
        (blend_dir.empty() || is_ensemble) && !env_present("BEAM_ENSEMBLE_RESERVE_BYTES");
    const bool automatic_batch = regular_root && !env_present("BEAM_B_MICRO") &&
        (automatic_width || cold_torch || env_bool("BEAM_CLUSTER_LAUNCH", false) ||
         !env_present("BEAM_RUNTIME_CONFIG_MODE"));
    // A direct fixed-K/fixed-B call can still need physical arena recovery.
    // A controller that already bound the arena keeps its one-shot launch.
    const bool selecting = automatic_width || automatic_batch || cold_torch ||
        (regular_root && env_present("BEAM_B_MICRO") && !env_present("BEAM_SINGLE_FRONTIER"));
    const int device_local_rank = distributed::select_cuda_device(placement.local_rank);
    std::cout << "communicator_rank=" << rank << " world_size=" << world_size
              << " node_local_rank=" << placement.local_rank << " local_world_size=" << placement.local_world_size
              << " cuda_ordinal=" << device_local_rank << '\n';
    NcclRuntime nccl_runtime = create_nccl_runtime(world_size, rank);
    DispatcherCollective collective{nccl_runtime.comm};
    const auto free_placement_control = [](std::uint32_t* ptr) { cudaFree(ptr); };
    std::unique_ptr<std::uint32_t, decltype(free_placement_control)>
        placement_control(nullptr, free_placement_control);
    // A standalone planner gets the eventual callback policy from its owner.
    const bool request_compact = env_u32("BEAM_COMPACT_HISTORY", 1) != 0 &&
        env_u32("BEAM_PREDICT_STATS_VERBOSE", 0) == 0 &&
        beam::native::HistoryBridge{}.accepts_compact()
#if BEAM_DEBUG_PATH_TRACE
        && !env_present("BEAM_TRACK_SOLUTION_PATH")
#endif
        ;
    bool compact_storage = request_compact;
    bool direct_history = false;
    bool packed_ordinal = false;
    const auto execution_protocol = [&](std::uint64_t k, const RuntimeConfig& config,
                                        const StaticMemoryPlan& plan, std::uint32_t stream1_transformer_micro) {
        return native_capacity::fields(
            cli_puzzle_id, cli_depth_limit, k, plan.derived.global_beam_width_effective,
            config.shard_count, config.stream4_batch_alignment, config.b_micro, config.ring_count,
            config.stream3_batch_candidates, config.stream4_batch_candidates,
            config.stream4_active_sort_slots, config.global_threshold_update_period_shards,
            plan.stream5_slot_count, plan.stream5_send_slot_capacity, plan.stream5_recv_slot_capacity,
            config.stream3_owner_tiled, config.stream5_shared_slot, config.stream5_compact_wire,
            config.reuse_retired_survivors, config.single_frontier,
            config.direct_ordinal,
            config.direct_ordinal ? 0ULL : plan.final_materialize_chunk_capacity,
            config.direct_ordinal ? 0ULL : plan.final_materialize_exchange_capacity,
            static_cast<std::uint64_t>(solve_bucket_mode), static_cast<std::uint64_t>(repair_resident_mode),
            solve_bucket_extra_depths, solve_bucket_stop_depth, solve_bucket_max_solutions,
            plan.final_history_entry_bytes, plan.frontier_states, MOVE_COUNT, direct_history,
            config.inference_parallelism, stream1_transformer_micro, solve_bucket_known_length);
    };
    using ExecutionPacket = decltype(execution_protocol(beam, std::declval<const RuntimeConfig&>(),
                                                         std::declval<const StaticMemoryPlan&>(), 0U));
    using ProblemPacket = decltype(native_capacity::problem<STATE_LEN>(
        std::declval<const std::string&>(), host_initial.v, host_target.v));
    // The graph packet grows with the compiled state, and visibility with
    // the rank ABI. Every gather, including the smaller setup and host
    // votes, is checked against this reservation at compile time.
    constexpr auto vote_row_bytes = std::max({sizeof(ExecutionPacket), sizeof(ProblemPacket),
        sizeof(distributed::locality::Visibility), sizeof(native_capacity::PlanVote)});
    ClusterVotes<vote_row_bytes> votes(nccl_runtime, world_size);
    if (world_size > 1U) {
        const bool enabled = env_bool("BEAM_FINAL_BIRTH_PLACEMENT", false);
        const auto single_frontier = env_u32("BEAM_SINGLE_FRONTIER", 0U);
        namespace locality = distributed::locality;
        const bool discover = enabled && !env_present("BEAM_FINAL_PHYSICAL_NODE_ID");
        const auto inventory = discover ? visible_cuda_devices() : std::vector<locality::Device>{};
        const auto device = static_cast<std::size_t>(device_local_rank) < inventory.size()
                                ? inventory[device_local_rank] : locality::Device{};
        const auto rows = votes.gather<11>(
            {static_cast<std::uint64_t>(enabled), enabled ? read_final_node_id() : unknown_final_node,
             static_cast<std::uint64_t>(single_frontier), static_cast<std::uint64_t>(request_compact),
             static_cast<std::uint64_t>(env_bool("BEAM_DIRECT_HISTORY", true)),
             static_cast<std::uint64_t>(discover), device[0], device[1],
             placement.local_world_size, placement.local_rank,
             static_cast<std::uint64_t>(env_u32("BEAM_COMPACT_FINAL_SELECTION", 1U) != 0U)},
            rank);
        compact_storage = std::all_of(rows.begin(), rows.end(), [](const auto& row){ return row[3] != 0; });
        direct_history = compact_storage &&
            std::all_of(rows.begin(), rows.end(), [](const auto& row){ return row[4] != 0; });
        // A wide reference donor can still use the compact wire but it
        // needs packing. Only switch the collective sequence unanimously.
        packed_ordinal = direct_history && !enabled &&
            std::all_of(rows.begin(), rows.end(), [](const auto& row) { return row[10] != 0; });
        if (std::any_of(rows.begin(), rows.end(), [&](const auto& row) { return row[0] != enabled; })) {
            throw std::runtime_error("BEAM_FINAL_BIRTH_PLACEMENT differs across ranks");
        }
        if (std::any_of(rows.begin(), rows.end(), [&](const auto& row) { return row[2] != single_frontier; })) {
            throw std::runtime_error("BEAM_SINGLE_FRONTIER differs across ranks");
        }
        if (enabled) {
            if (std::all_of(rows.begin(), rows.end(), [](const auto& row) {
                    return row[1] < unknown_final_node;
                })) {
                collective.final_node_ids.reserve(world_size);
                for (const auto& row : rows) {
                    collective.final_node_ids.push_back(static_cast<std::uint32_t>(row[1]));
                }
            } else if (std::all_of(rows.begin(), rows.end(), [](const auto& row) { return row[5] != 0; })) {
                // Partial or malformed explicit labels must never be mixed
                // with guessed labels. All ranks derive the same partition.
                std::vector<locality::Peer> peers;
                for (const auto& row : rows)
                    peers.push_back({{row[6], row[7]}, static_cast<std::uint32_t>(row[8]),
                                     static_cast<std::uint32_t>(row[9])});
                const auto masks = votes.gather(locality::visible_peers(peers, inventory));
                collective.final_node_ids = locality::groups(peers, masks);
                collective.final_cuda_groups = !collective.final_node_ids.empty();
            }
            std::cout << "final_locality=" << (collective.final_cuda_groups ? "cuda_group" :
                         collective.final_node_ids.empty() ? "unknown" : "explicit_physical");
            if (collective.final_cuda_groups) std::cout << " group_first_rank=" << collective.final_node_ids[rank];
            std::cout << '\n';
            std::uint32_t* control = nullptr;
            BEAM_CUDA_CHECK(cudaMalloc(&control, 2ULL * world_size * (world_size + 1ULL)
                                                  * sizeof(std::uint32_t)));
            placement_control.reset(control);
            collective.final_placement_control = control;
        }
    }
    const auto requested_rows = env_u32("BEAM_B_MICRO", 0);
    const auto requested_charge = env_u64("BEAM_GPU_HEADROOM_BYTES", 0);
    if (world_size > 1U) {
        // Agree before a request-dependent branch can enter a different
        // number of collectives. Node IDs and local device ordinals may differ.
        const auto request = native_capacity::fields(automatic_width, beam, automatic_batch,
            regular_root, cli_depth_limit, cli_puzzle_id, requested_rows, requested_charge, manual_layout,
            env_present("BEAM_STREAM5_SHARED_SLOT"), env_u32("BEAM_STREAM5_SHARED_SLOT", 0),
            env_present("BEAM_SINGLE_FRONTIER"), selecting, benchmark_grow_steps, grow_copy_only,
            env_bool("BEAM_CALIBRATION_PLAN_SESSION", false), env_u32("BEAM_STREAM1_CONCURRENCY", 1),
            env_u32("BEAM_STREAM1_TRANSFORMER_MICRO", 0), env_u32("BEAM_ENSEMBLE_INFERENCE_MICRO", 0),
            stream1_model.backend, stream1_model.output_dim, stream1_model.num_classes,
            stream1_model.hidden1, stream1_model.hidden2, stream1_model.normalization,
            stream1_model.dtype, resolved_stream1_executor, STATE_LEN, STATE_STORAGE_LEN, MOVE_COUNT,
            score_mode, plan_only, component_only, is_ensemble, !blend_dir.empty(), cold_torch);
        for (const auto& row : votes.gather(request))
            if (row != request) throw std::runtime_error("cluster ranks disagree on the search request");
        // The same suffix ID and final hash must denote the same path at
        // every rank, including when a remote rank reports the first hit.
        const auto goal_request = native_capacity::fields(
            env_u32("BEAM_SOLVED_NEIGHBORHOOD_RADIUS", 0),
            env_u64("BEAM_SOLVED_NEIGHBORHOOD_MAX_ENTRIES", 0),
            env_u32("BEAM_STREAM2_SUFFIX_RADIUS", 0),
            env_u64("BEAM_STREAM2_SUFFIX_MAX_COUNT", 0),
            env_present("BEAM_STREAM2_SUFFIX_BACKEND") ?
                1U + parse_stream2_suffix_backend(std::getenv("BEAM_STREAM2_SUFFIX_BACKEND")) : 0U,
            env_bool("BEAM_AUTO_GOAL", false), env_bool("BEAM_CANONICAL_GOAL_SUFFIX", false));
        for (const auto& peer : votes.gather(goal_request))
            if (peer != goal_request) throw std::runtime_error("cluster goal policies disagree");
        const auto identity = native_capacity::problem<STATE_LEN>(
            loaded_graph_hash, host_initial.v, host_target.v);
        for (const auto& row : votes.gather(identity))
            if (row != identity) throw std::runtime_error("cluster graph, root or target mismatch");
    }
    if (score_mode == scorer::Mode::invalid)
        throw std::runtime_error("BEAM_STREAM1_MODE must be model or uniform");
    if (use_libtorch_stream1_executor && stream1_uniform_score)
        throw std::runtime_error("BEAM_STREAM1_MODE=uniform is incompatible with BEAM_STREAM1_EXECUTOR=libtorch_eager");
    if (automatic_width && !regular_root)
        throw std::invalid_argument("max requires one regular search root with the automatic planner");
    const DispatcherCollective* collective_ptr = world_size > 1U ? &collective : nullptr;
    // Own the move table for the same lifetime as the captured graphs.
    // Reserve it before the free-memory snapshot on planning and live ranks.
    std::uint32_t* stream2_delta = nullptr;
    beam::native::ScopeExit changes_owner([&] { if (stream2_delta) cudaFree(stream2_delta); });
    if (env_bool("BEAM_STREAM2_SHARE_PARENT_HASH", false)) {
        const auto table = stream2_changes(host_generators.data());
        const auto bytes = table.size() * sizeof(std::uint32_t);
        BEAM_CUDA_CHECK(cudaMalloc(&stream2_delta, bytes));
        BEAM_CUDA_CHECK(cudaMemcpy(stream2_delta, table.data(), bytes, cudaMemcpyHostToDevice));
        std::cout << "stream2_changed_positions="
                  << std::accumulate(table.begin(), table.begin() + MOVE_COUNT, std::uint64_t{0})
                  << "\nstream2_change_table_bytes=" << bytes << "\n";
    }
    // Account for the actual touch and suffix tables before sizing the frontier.
    const ZobristTable host_zobrist = make_deterministic_zobrist(0xC0DEC0DEULL);
    std::vector<RepairTask> repair_tasks;
    if (repair_resident_mode) {
        const std::filesystem::path repair_solutions_csv = env_path("BEAM_REPAIR_SOLUTIONS_CSV", "");
        const std::uint32_t repair_k1_radius =
            env_u32("BEAM_REPAIR_K1_RADIUS", env_u32("BEAM_SOLVED_NEIGHBORHOOD_RADIUS", 0));
        const std::uint32_t repair_search_depth =
            env_u32("BEAM_REPAIR_SEARCH_DEPTH", cli_depth_limit);
        const std::uint64_t repair_first_solution = env_u64("BEAM_REPAIR_FIRST_SOLUTION", 0);
        const std::uint64_t repair_MAX_solutions = env_u64("BEAM_REPAIR_MAX_SOLUTIONS", 0);
        const auto& initial_states = repair_initial_states;
        const std::vector<RepairSolutionAssembly> repair_solutions =
            build_repair_solutions_from_csv(
                repair_solutions_csv,
                initial_states,
                host_generators,
                host_move_names,
                repair_k1_radius,
                repair_search_depth,
                repair_first_solution,
                repair_MAX_solutions);
        for (const RepairSolutionAssembly& solution : repair_solutions) {
            repair_tasks.insert(repair_tasks.end(), solution.tasks.begin(), solution.tasks.end());
        }
        if (repair_tasks.empty()) {
            throw std::runtime_error("repair resident mode produced no segment tasks");
        }
        host_initial = repair_tasks.front().start_state;
        host_target = repair_tasks.front().target_state;
        std::cout << "repair_resident_mode=1\n";
        std::cout << "repair_solutions_csv=" << repair_solutions_csv.string() << "\n";
        std::cout << "repair_segment_tasks=" << repair_tasks.size() << "\n";
        std::cout << "repair_k1_radius=" << repair_k1_radius << "\n";
        std::cout << "repair_search_depth=" << repair_search_depth << "\n";
    }
    SolvedNeighborhoodRuntime solved_neighborhood;
    Stream2SuffixRuntime stream2_suffix;
    beam::native::ScopeExit neighborhood_owner([&] { solved_neighborhood.destroy(); });
    beam::native::ScopeExit suffix_owner([&] { stream2_suffix.destroy(); });
    const auto table_start = std::chrono::steady_clock::now();
    std::exception_ptr table_error;
    try {
        HostSolvedNeighborhood initial_solved_neighborhood =
            build_solved_neighborhood_host(host_target, host_generators, host_zobrist);
        if (repair_resident_mode && initial_solved_neighborhood.enabled()) {
            const std::uint64_t stable_bucket_scale_ppm =
                env_u64("BEAM_REPAIR_K1_STABLE_BUCKET_SCALE_PPM", 2'000'000ULL);
            if (stable_bucket_scale_ppm > (UINT64_MAX - 999'999ULL) / initial_solved_neighborhood.bucket_count)
                throw std::overflow_error("resident K1 stable bucket scale overflow");
            const std::uint64_t scaled_bucket_count = next_power_of_two_u64(
                std::max<std::uint64_t>(
                    initial_solved_neighborhood.bucket_count,
                    (static_cast<std::uint64_t>(initial_solved_neighborhood.bucket_count) *
                         stable_bucket_scale_ppm +
                     999'999ULL) /
                        1'000'000ULL));
            if (scaled_bucket_count > std::numeric_limits<std::uint32_t>::max()) {
                throw std::runtime_error("resident K1 stable bucket count exceeds uint32 range");
            }
            if (scaled_bucket_count != initial_solved_neighborhood.bucket_count) {
                initial_solved_neighborhood = build_solved_neighborhood_host(
                    host_target,
                    host_generators,
                    host_zobrist,
                    static_cast<std::uint32_t>(scaled_bucket_count));
            }
            std::cout << "repair_k1_stable_bucket_count=" << initial_solved_neighborhood.bucket_count << "\n";
            std::cout << "repair_k1_stable_bucket_scale_ppm=" << stable_bucket_scale_ppm << "\n";
        }
        solved_neighborhood =
            upload_solved_neighborhood_runtime(std::move(initial_solved_neighborhood));
        stream2_suffix = build_stream2_suffix_runtime(host_generators);
    } catch (...) {
        table_error = std::current_exception();
    }
    if (world_size > 1U) {
        const auto ready = native_capacity::fields(static_cast<bool>(table_error),
            solved_neighborhood.entry_count, solved_neighborhood.bucket_count,
            stream2_suffix.entry_count, stream2_suffix.backend);
        for (const auto& peer : votes.gather(ready)) {
            if (peer != ready && !table_error)
                throw std::runtime_error("cluster goal tables failed or disagree");
        }
    }
    if (table_error) std::rethrow_exception(table_error);
    const auto table_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - table_start).count();
    const auto configured_history = parse_history_mode();
    const auto history_mode = grow_copy_only ? CandidateHistoryMode::CopySlots : configured_history;
    const auto history_slot_count = env_u32("BEAM_HISTORY_SLOT_COUNT", 3);
    if (!history_slot_count) throw std::invalid_argument("empty history slot ring");
    using HostMode = history_host::Mode;
    const auto host_mode = grow_copy_only ? HostMode::CopySlots :
                           history_mode == CandidateHistoryMode::StaticHybrid ? HostMode::StaticHybrid :
                           history_mode == CandidateHistoryMode::Disk ? HostMode::Disk : HostMode::Ram;
    const auto host_snapshot = host_inputs.snapshot();
    const auto cohort = host_memory::HistoryCohort::agree(placement,
        {host_mode, history_slot_count, request_compact, env_u32("BEAM_HISTORY_CHUNKED_PIN", 0) != 0,
         placement.node_share(native_history_ram), native_headroom}, host_snapshot,
        [&](const auto& fields) {
            using Packet = std::decay_t<decltype(fields)>;
            if (world_size == 1U) return std::vector<Packet>{fields};
            return votes.gather(fields);
        });
    const auto host_admission = [&](const StaticMemoryPlan& p) {
        const auto check = cohort.check(p.frontier_states, MOVE_COUNT, host_snapshot);
        if (!check.fits) throw host_memory::HistoryCapacityError(check.reason());
        return check;
    };
    const auto check_before_pin = [&](const StaticMemoryPlan& p, bool measurement) {
        // Startup may run on a subset of ranks after a local plan failure.
        // Only live ranks with an agreed execution plan may vote here.
        const auto check = cohort.check(p.frontier_states, MOVE_COUNT, host_inputs.snapshot());
        if (!measurement && world_size > 1U) {
            const auto rows = votes.gather(native_capacity::fields(check.fits,
                check.required, check.headroom, check.available));
            for (const auto& row : rows) {
                if (!row[0]) {
                    auto peer = check;
                    peer.required = row[1];
                    peer.headroom = row[2];
                    peer.available = row[3];
                    throw host_memory::HistoryCapacityError(peer.reason());
                }
            }
        }
        if (!check.fits) throw host_memory::HistoryCapacityError(check.reason());
        return check;
    };
    // Query the loaded kernel before charging free memory, including lazy
    // module setup. The same collective already agrees on the device budget.
    const auto rank_mark_candidates = stream3_mark_resident_candidates();
    const auto rank_sort = stream4_mark_residency();
    auto sort_residency = rank_sort;
    std::uint64_t cohort_thread_rows = 0;
    // The direct runner has no Python calibration helper. On this cold
    // path inspect the loaded kernels once, before the free-memory snapshot.
    // Do not launch a timing trial for every candidate K. Explicit rank
    // profiles and the adapter's measured partition always take precedence.
    const bool cold_projection = (automatic_width || automatic_batch) && !use_libtorch_stream1_executor &&
        stream1_model.backend == STREAM1_BACKEND_MLP &&
        !env_present("BEAM_STREAM1_FOLDED_PROFILE") &&
        !env_present("BEAM_STREAM1_PACK_FOLDED_ROWS") &&
        env_path("BEAM_STREAM1_MODE", "model") != "uniform";
    FoldedResidency projection_caps{};
    std::uint64_t readouts = scorer::either;
    if (automatic_batch || cold_projection || is_ensemble) {
        cudaDeviceProp info{};
        BEAM_CUDA_CHECK(cudaGetDeviceProperties(&info, device_local_rank));
        if (is_ensemble) readouts = scorer::readouts(info.major, std::getenv("BEAM_ENSEMBLE_BACKEND"));
        cohort_thread_rows = static_cast<std::uint64_t>(info.multiProcessorCount) *
                             info.maxThreadsPerMultiProcessor;
        if (cold_projection)
            projection_caps = stream1_folded_residency(stream1_weights::network_dims(stream1_model), info);
    }
    std::size_t free_before = 0;
    std::size_t total_before = 0;
    BEAM_CUDA_CHECK(cudaMemGetInfo(&free_before, &total_before));
    const auto rank_free_at_startup = free_before;
    if(!blend_dir.empty() || (use_libtorch_stream1_executor && env_present("BEAM_ENSEMBLE_RESERVE_BYTES"))) {
        // Calibrated ATen/model reserve applies to ordinary LibTorch MLPs too.
        const bool calibrated_torch=is_ensemble || blend_dir.empty();
        // Keep the runner's minimum reservation. The cold path physically
        // prices the model and forward before accepting any larger frontier.
        const auto initial_reserve = cold_torch ? (512ULL << 20) : (4ULL << 30);
        const std::size_t blend_reserve=calibrated_torch
            ? env_u64("BEAM_ENSEMBLE_RESERVE_BYTES",initial_reserve)
            : env_u64("BEAM_BENCHMARK_BLEND_RESERVE_BYTES",4ULL*1024*1024*1024);
        if(blend_reserve<(512ULL<<20) ||
           (!calibrated_torch && blend_reserve!=(4ULL<<30) && !env_present("BEAM_BENCHMARK_PLAN_ONLY") && !env_present("BEAM_BENCHMARK_FRONTIER_FILE")))
            throw std::runtime_error("calibrated blend reserve is benchmark-only and must be at least512MiB");
        if(free_before<=blend_reserve) throw std::runtime_error("insufficient blend GPU reserve");
        free_before-=blend_reserve;
    }
    // Even a single-node pair must agree on the collective sequence and credits.
    const bool cluster_search = world_size > 1U;
    std::size_t planning_free = free_before;
    auto mark_candidates = rank_mark_candidates;
    if (cluster_search) {
        for (const auto& row : votes.gather(native_capacity::fields(
                 free_before, rank_mark_candidates, rank_sort.blocks_per_wave,
                 rank_sort.concurrent_blocks, cohort_thread_rows, readouts))) {
            planning_free = std::min(planning_free, static_cast<std::size_t>(row[0]));
            mark_candidates = std::max(mark_candidates, row[1]);
            sort_residency.blocks_per_wave = std::min(sort_residency.blocks_per_wave, row[2]);
            sort_residency.concurrent_blocks = std::max(sort_residency.concurrent_blocks, row[3]);
            cohort_thread_rows = std::max(cohort_thread_rows, row[4]);
            readouts &= row[5];
        }
    }
    if (is_ensemble) common_cutlass = scorer::use_cutlass(readouts);
    // This is the common entry to arithmetic planning, not a collective
    // inside run_plan. A failed startup allocation may leave only a subset
    // of workers in run_plan. Every proposal is made by the full cohort.
    native_capacity::PlanGather gather_plans;
    if (cluster_search) gather_plans = [&](const native_capacity::PlanVote& local) {
        return votes.gather(local);
    };
    const auto cohort_build = [&](std::uint64_t k, std::uint32_t rows = 0,
                                  std::uint64_t charge = 0,
                                  const RuntimeConfigBuild* failed = nullptr) {
        return build_runtime_config_from_budget(k, world_size, rank, stream1_model,
            planning_free, mark_candidates, compact_storage, sort_residency,
            rows, charge, false, 0, direct_history, gather_plans, failed, packed_ordinal);
    };
    std::uint64_t cold_forwards = 0, cold_reserved_growth = 0;
    // Allocation and graph capture use the production implementation. A
    // startup measurement returns before any search, history or output.
    const auto run_plan = [&](std::uint64_t beam, const RuntimeConfigBuild& config_build,
                              std::uint64_t* startup_overhead) -> int {
    const RuntimeConfig config = config_build.config;
    const std::uint32_t stream1_transformer_micro =
        stream1_model.backend == STREAM1_BACKEND_PIECE_TRANSFORMER
            ? env_u32("BEAM_STREAM1_TRANSFORMER_MICRO", config.b_micro)
            : config.b_micro;
    if (stream1_model.backend == STREAM1_BACKEND_PIECE_TRANSFORMER &&
        (stream1_transformer_micro == 0U || stream1_transformer_micro > config.b_micro)) {
        throw std::runtime_error("BEAM_STREAM1_TRANSFORMER_MICRO must be in [1, B_MICRO]");
    }
    const StaticMemoryPlan plan = config_build.plan;
    const auto owner_record_bytes = config.stream5_compact_wire
        ? sizeof(owner_wire::Record) : sizeof(CandidateMeta);
    std::cout << "B_MICRO=" << config.b_micro << "\n";
    std::cout << "STREAM1_CONCURRENCY=" << config.inference_parallelism << "\n";
    std::cout << "STREAM3_RING_SLOTS=" << config_build.stream3_ring_slots << "\n";
    std::cout << "STREAM4_BATCH_CANDIDATES=" << config.stream4_batch_candidates << "\n";
    std::cout << "STREAM4_ACTIVE_SORT_SLOTS=" << config.stream4_active_sort_slots << "\n";
    std::cout << "STREAM3_OWNER_TILED=" << static_cast<unsigned>(config.stream3_owner_tiled) << "\n";
    std::cout << "STREAM5_SLOT_COUNT=" << plan.stream5_slot_count << "\n";
    std::cout << "WORLD_SIZE=" << config.world_size << "\n";
    std::cout << "LOCAL_RANK=" << config.local_rank << "\n";
    std::cout << "STREAM5_SHARED_SLOT=" << static_cast<unsigned>(config.stream5_shared_slot) << "\n";
    std::cout << "FINAL_DONOR_ENTRY_BYTES=" << (world_size > 1U ? plan.final_selected_entry_bytes : 0U) << "\n";
    std::cout << "FINAL_HISTORY_STORAGE_BYTES=" << plan.final_history_entry_bytes << "\n";
    std::cout << "STREAM5_COMPACT_WIRE=" << static_cast<unsigned>(config.stream5_compact_wire)
              << "\nSTREAM5_RECORD_BYTES=" << owner_record_bytes << "\n";
    // This is a result contract, including release CLI/torchrun launches.
    std::cout << "GLOBAL_BEAM_WIDTH_EFFECTIVE=" << plan.derived.global_beam_width_effective << "\n";
    std::cout << "RING_COUNT=" << config.ring_count << "\n";
    std::cout << "SHARD_COUNT=" << config.shard_count << "\n";
    std::cout << "reuse_retired_survivors=" << static_cast<unsigned>(plan.config.reuse_retired_survivors) << "\n"
              << "survivor_overlap_bytes=" << plan.survivor_overlap_bytes << "\n"
              << "single_frontier=" << static_cast<unsigned>(plan.config.single_frontier) << "\n"
              << "single_frontier_binding=1\n"
              << "ordinal_packet_capacity=" << plan.ordinal_packet_capacity << "\n"
              << "final_birth_placement=" << static_cast<unsigned>(collective.final_placement_control != nullptr) << "\n";
    if (cluster_search && !startup_overhead) {
        const auto protocol = execution_protocol(beam, config, plan, stream1_transformer_micro);
        for (const auto& row : votes.gather(protocol))
            if (row != protocol) throw std::runtime_error("cluster ranks disagree on search or exchange geometry");
        std::cout << "cluster_plan_admitted=1 planning_free_bytes=" << planning_free
                  << " global_beam=" << plan.derived.global_beam_width_effective << '\n';
    }
    if (BEAM_ENABLE_DEBUG_LOGS || benchmark_grow_steps || env_bool("BEAM_BENCHMARK_PLAN_ONLY", false)) {
        std::cout << "ring_depth_tuning=1\n";
        std::cout << "puzzle_id=" << cli_puzzle_id << "\n";
        std::cout << "depth_limit=" << cli_depth_limit << "\n";
        std::cout << "RUNTIME_CONFIG_MODE=" << (config_build.manual_config ? "manual" : "auto") << "\n";
        std::cout << "USER_GLOBAL_BEAM_WIDTH=" << beam << "\n";
        std::cout << "CUDA_DEVICE_LOCAL_RANK=" << device_local_rank << "\n";
        std::cout << "STREAM1_ROWS_PER_JOB=" << stream1_inference_rows(config.b_micro, stream1_model) << "\n";
        std::cout << "RING_SLOT_COUNT=" << plan.derived.ring_slot_count << "\n";
        std::cout << "STREAM3_BATCH_CANDIDATES=" << config.stream3_batch_candidates << "\n";
        std::cout << "STREAM5_BATCH_CANDIDATES=" << config.stream3_batch_candidates << "\n";
        std::cout << "SHARD_BUFFER_COUNT=" << config.shard_buffer_count << "\n";
        std::cout << "STORAGE_SHARD_COUNT=" << plan.storage_shard_count << "\n";
        std::cout << "STREAM4_TRIGGER_CANDIDATES=" << config.stream4_trigger_candidates << "\n";
        std::cout << "STREAM4_BATCH_ALIGNMENT=" << config.stream4_batch_alignment << "\n";
        std::cout << "SHARD_CAPACITY_CANDIDATES=" << config.shard_capacity_candidates << "\n";
        std::cout << "SHARD_CAPACITY_SCALE_PPM=" << config.shard_capacity_scale_ppm << "\n";
        std::cout << "GLOBAL_SPILL_CAPACITY=" << config.global_spill_capacity << "\n";
        std::cout << "GLOBAL_SPILL_SCALE_PPM=" << config.global_spill_scale_ppm << "\n";
        std::cout << "STREAM5_RECV_CAPACITY_SCALE_PPM=" << config.stream5_recv_capacity_scale_ppm << "\n";
        std::cout << "FINAL_MATERIALIZE_CHUNK_CANDIDATES=" << config.final_materialize_chunk_candidates << "\n";
        std::cout << "FINAL_MATERIALIZE_EXCHANGE_SCALE_PPM=" << config.final_materialize_exchange_scale_ppm << "\n";
        std::cout << "STREAM5_SEND_SLOT_CANDIDATES=" << plan.stream5_send_slot_capacity << "\n";
        std::cout << "STREAM5_RECV_SLOT_CANDIDATES=" << plan.stream5_recv_slot_capacity << "\n";
        std::cout << "FINAL_MATERIALIZE_EXCHANGE_CANDIDATES=" << plan.final_materialize_exchange_capacity << "\n";
        std::cout << "N_LOCAL=" << local_frontier_capacity(config) << "\n";
        std::cout << "LOGICAL_SHARD_SIZE=" << logical_shard_size_for(config) << "\n";
        std::cout << "GROSS_CANDIDATES_PER_DEPTH_EST=" << config_build.gross_candidates_per_depth_est << "\n";
        std::cout << "STREAM3_JOBS_PER_DEPTH_EST=" << config_build.stream3_jobs_per_depth_est << "\n";
        std::cout << "STREAM3_SORT_WORK_UNITS_EST=" << config_build.stream3_sort_work_units_est << "\n";
        std::cout << "STREAM4_FLOW_SCALE_PPM=" << config_build.stream4_flow_scale_ppm << "\n";
        std::cout << "STREAM4_INPUT_CANDIDATES_PER_DEPTH_EST=" << config_build.stream4_input_candidates_per_depth_est << "\n";
        std::cout << "STREAM4_JOBS_PER_SHARD_EST=" << config_build.stream4_jobs_per_shard_est << "\n";
        std::cout << "STREAM4_JOBS_PER_DEPTH_EST=" << config_build.stream4_jobs_per_depth_est << "\n";
        std::cout << "STREAM4_WAVES_PER_DEPTH_EST=" << config_build.stream4_waves_per_depth_est << "\n";
        std::cout << "STREAM4_SORT_WORK_UNITS_EST=" << config_build.stream4_sort_work_units_est << "\n";
        std::cout << "GLOBAL_THRESHOLD_UPDATE_PERIOD_SHARDS=" << config.global_threshold_update_period_shards << "\n";
        std::cout << "BEAM_WIDTH_ALIGNMENT=" << plan.derived.beam_width_alignment << "\n";
        std::cout << "SCORE_SCALE=" << SCORE_SCALE << "\n";
        std::cout << "SCORE_MAX_KEY=" << SCORE_MAX_KEY << "\n";
        std::cout << "SCORE_BIN_COUNT=" << SCORE_BIN_COUNT << "\n";
        std::cout << "SOLVED_RESULT_CAPACITY=" << config.solved_result_capacity << "\n";
        std::cout << "gpu_total_bytes=" << total_before << "\n";
        std::cout << "gpu_free_before_bytes=" << free_before << "\n";
        std::cout << "gpu_headroom_bytes=" << config_build.gpu_headroom_bytes << "\n";
        std::cout << "gpu_budget_bytes=" << config_build.gpu_budget_bytes << "\n";
        std::cout << "static_allocation_bytes=" << plan.total_device_bytes << "\n";
        std::cout << "estimated_non_static_device_bytes=" << config_build.estimated_non_static_device_bytes << "\n";
        std::cout << "estimated_required_device_bytes=" << config_build.estimated_required_device_bytes << "\n";
        std::cout << "current_frontier_bytes=" << plan.current_frontier_bytes << "\n";
        std::cout << "solved_bytes=" << plan.solved_bytes << "\n";
        std::cout << "scratch_pool_bytes=" << plan.scratch_pool_bytes << "\n";
        std::cout << "layout_phase1_streams_bytes=" << plan.layout_phase1_streams_bytes << "\n";
        std::cout << "layout_phase2_select_bytes=" << plan.layout_phase2_select_bytes << "\n";
        std::cout << "layout_phase3_materialize_bytes=" << plan.layout_phase3_materialize_bytes << "\n";
        std::cout << "layout_streams_bytes=" << plan.layout_streams_bytes << "\n";
        std::cout << "layout_final_budget_bytes=" << plan.layout_final_budget_bytes << "\n";
        std::cout << "layout_final_bytes=" << plan.layout_final_bytes << "\n";
        std::cout << "frontier_state_capacity=" << plan.frontier_states << "\n";
    }

    const auto benchmark_frontier=env_path("BEAM_BENCHMARK_FRONTIER_FILE", "");
    if(!startup_overhead && env_bool("BEAM_BENCHMARK_PLAN_ONLY",false)) {
        std::cout << "benchmark_plan_only=1 admitted_global_beam=" << plan.derived.global_beam_width_effective << "\n";
        return 0;
    }
    if (benchmark_grow_steps && (cli_depth_limit < benchmark_grow_steps ||
        !benchmark_frontier.empty() || repair_resident_mode || solve_bucket_mode))
        throw std::invalid_argument("natural calibration requires depth >= steps without fixture/repair/collection");
    const auto benchmark_repeats=env_u32("BEAM_BENCHMARK_FRONTIER_REPEATS",1);
    if(!benchmark_frontier.empty() && (benchmark_repeats==0 || benchmark_repeats>16 || cli_depth_limit!=benchmark_repeats || repair_resident_mode || solve_bucket_mode))
        throw std::runtime_error("benchmark frontier requires bounded repeats without repair/solution collection");
#if BEAM_ENABLE_DEBUG_LOGS
    std::cout << "real_assets=enabled\n";
    std::cout << "generator_path=" << generator_path.string() << "\n";
    std::cout << "puzzle_info_path=" << puzzle_info_path.string() << "\n";
    std::cout << "test_csv_path=" << test_csv_path.string() << "\n";
    std::cout << "start_state_override=" << (start_override_enabled ? 1 : 0) << "\n";
    std::cout << "target_state_override=" << (target_override_enabled ? 1 : 0) << "\n";
    std::cout << "solve_bucket_mode=" << (solve_bucket_mode ? 1 : 0) << "\n";
    if (solve_bucket_mode) {
        std::cout << "solve_bucket_extra_depths=" << solve_bucket_extra_depths << "\n";
        std::cout << "solve_bucket_known_length=" << solve_bucket_known_length << "\n";
        std::cout << "solve_bucket_result_tsv=" << solve_bucket_result_path.string() << "\n";
    }
    std::cout << "weight_dir=" << weight_dir.string() << "\n";
    std::cout << "stream1_model_state_len=" << stream1_model.state_len << "\n";
    std::cout << "stream1_model_num_classes=" << stream1_model.num_classes << "\n";
    std::cout << "stream1_model_hidden1=" << stream1_model.hidden1 << "\n";
    std::cout << "stream1_model_hidden2=" << stream1_model.hidden2 << "\n";
    std::cout << "stream1_model_residual_count=" << stream1_model.residual_count << "\n";
    std::cout << "stream1_model_output_dim=" << stream1_model.output_dim << "\n";
    std::cout << "stream1_model_dtype=" << (stream1_model.dtype == STREAM1_DTYPE_BF16 ? "bf16" : "fp16") << "\n";
    std::cout << "stream1_model_normalization="
              << (stream1_model.normalization == STREAM1_NORM_LAYERNORM ? "layernorm" : "none") << "\n";
    std::cout << "stream1_model_weight_bytes=" << stream1_weights::total_host_weight_bytes(host_weights) << "\n";
    std::cout << "solved_neighborhood_radius=" << solved_neighborhood.radius << "\n";
    std::cout << "solved_neighborhood_entries=" << solved_neighborhood.entry_count << "\n";
    std::cout << "solved_neighborhood_bucket_count=" << solved_neighborhood.bucket_count << "\n";
    std::cout << "solved_neighborhood_device_bytes=" << solved_neighborhood.device_bytes << "\n";
    std::cout << "stream2_suffix_radius=" << stream2_suffix.radius << "\n";
    std::cout << "stream2_suffix_backend=" << stream2_suffix.backend_name << "\n";
    std::cout << "stream2_suffix_entries=" << stream2_suffix.entry_count << "\n";
    std::cout << "stream2_suffix_device_bytes=" << stream2_suffix.device_bytes << "\n";
#endif

    StaticDeviceMemory memory;
    beam::native::ScopeExit arena_owner([&] { free_static_device_memory(memory); });
    allocate_static_device_memory(plan, memory);
    BEAM_CUDA_CHECK(cudaMemset(memory.allocation, 0, memory.allocation_bytes));
    BEAM_CUDA_CHECK(cudaMemset(memory.current_frontier_states, 0, plan.current_frontier_bytes));
    if (rank == 0U) {
        BEAM_CUDA_CHECK(cudaMemcpy(memory.current_frontier_states, &host_initial, sizeof(State128), cudaMemcpyHostToDevice));
    }
    BEAM_CUDA_CHECK(cudaMemset(memory.streams.current_threshold, 0xff, 2ULL * sizeof(std::uint32_t)));
    BEAM_CUDA_CHECK(cudaMemset(memory.streams.threshold_initialized, 0, 2ULL * sizeof(std::uint32_t)));
    BEAM_CUDA_CHECK(cudaMemset(memory.streams.current_threshold_active_index, 0, sizeof(std::uint32_t)));
    BEAM_CUDA_CHECK(cudaMemset(memory.streams.threshold_request_local, 0, sizeof(std::uint32_t)));
    BEAM_CUDA_CHECK(cudaMemset(memory.streams.threshold_request_global, 0, sizeof(std::uint32_t)));

#if defined(__linux__)
    if(!startup_overhead && env_bool("BEAM_CALIBRATION_COMPONENT_ONLY",false)) {
        std::cout<<component_probe::run(plan,memory,nccl_runtime.comm).dump()<<std::endl;
        return 0;
    }
#endif
    std::size_t free_after = 0;
    std::size_t total_after = 0;
    BEAM_CUDA_CHECK(cudaMemGetInfo(&free_after, &total_after));
#if BEAM_ENABLE_DEBUG_LOGS
    std::cout << "gpu_free_after_static_alloc_bytes=" << free_after << "\n";
    std::cout << "runner_phase=allocations_done\n";
#endif

    std::uint8_t* generators = nullptr;
    State128* central_state = nullptr;
    Hash128* zobrist = nullptr;
    beam::native::ScopeExit input_owner([&] {
        cudaFree(generators); cudaFree(central_state); cudaFree(zobrist);
    });
    BEAM_CUDA_CHECK(cudaMalloc(&generators, host_generators.size()));
    BEAM_CUDA_CHECK(cudaMalloc(&central_state, sizeof(State128)));
    BEAM_CUDA_CHECK(cudaMalloc(&zobrist, STATE_STORAGE_LEN * STATE_VALUE_PAD * sizeof(Hash128)));
    require_aligned(generators, 16, "generators");
    require_aligned(central_state, alignof(State128), "central_state");
    require_aligned(zobrist, alignof(Hash128), "zobrist");
    BEAM_CUDA_CHECK(cudaMemcpy(generators, host_generators.data(), host_generators.size(), cudaMemcpyHostToDevice));
    BEAM_CUDA_CHECK(cudaMemcpy(central_state, &host_target, sizeof(State128), cudaMemcpyHostToDevice));
    BEAM_CUDA_CHECK(cudaMemcpy(zobrist, &host_zobrist[0][0], STATE_STORAGE_LEN * STATE_VALUE_PAD * sizeof(Hash128), cudaMemcpyHostToDevice));
    stream1_weights::DeviceWeights device_weights;
    stream1_weights::ScratchAllocation stream1_scratch;
    State128* frontier_gather = nullptr;
    beam::native::ScopeExit scorer_owner([&] {
        if (frontier_gather) cudaFree(frontier_gather);
        stream1_weights::free_stream1_scratch(stream1_scratch);
        stream1_weights::free_weights(device_weights);
    });
    if (use_libtorch_stream1_executor && memory.frontier_logical_to_physical) {
        // Acquired before launcher accounting and released after dispatch sync.
        BEAM_CUDA_CHECK(cudaMalloc(&frontier_gather, mapped_gather_bytes(config)));
    }
    if(!blend_dir.empty()) {
        BEAM_CUDA_CHECK(cudaMalloc(&stream1_scratch.transformer_numeric_error,sizeof(std::uint32_t)));
        BEAM_CUDA_CHECK(cudaMemset(stream1_scratch.transformer_numeric_error,0,sizeof(std::uint32_t)));
    }
    stream1_weights::TransformerNetworkViewHolder transformer_view_holder;
    std::optional<Stream1ExecutionContract> transformer_execution_contract;
    if (!use_libtorch_stream1_executor) {
        device_weights = stream1_weights::upload_weights(host_weights);
        if (stream1_model.backend == STREAM1_BACKEND_PIECE_TRANSFORMER) {
            transformer_view_holder = stream1_weights::transformer_network_view(
                device_weights.transformer, stream1_model);
        }
        if (stream1_model.backend == STREAM1_BACKEND_PIECE_TRANSFORMER &&
            stream1_model.state_len == 96U) {
            int admission_device=0;
            cudaDeviceProp admission_properties{};
            BEAM_CUDA_CHECK(cudaGetDevice(&admission_device));
            BEAM_CUDA_CHECK(cudaGetDeviceProperties(&admission_properties,admission_device));
            const auto ln_occupancy=observe_stream1_layernorm_occupancy_cuda();
            transformer_execution_contract.emplace(transformer_view_holder.view,
                admission_properties.major*10+admission_properties.minor,
                stream1_transformer_has_hopper_launch_path(),config.b_micro,
                stream1_transformer_micro,config.inference_parallelism,transformer_launch_policies,ln_occupancy,
                resolved_stream1_executor==Stream1Executor::NativeGraph);
        }
        const std::uint32_t scratch_b_micro =
            stream1_model.backend == STREAM1_BACKEND_PIECE_TRANSFORMER ? stream1_transformer_micro : config.b_micro;
        stream1_scratch =
            stream1_weights::alloc_stream1_scratch(stream1_model, scratch_b_micro, config.inference_parallelism);
    }
    // A native MLP has no transformer error buffer. Full-frontier calibration
    // still needs a valid all-rank ready/barrier payload on Stream5.
    if(!benchmark_frontier.empty() && stream1_scratch.transformer_numeric_error==nullptr) {
        BEAM_CUDA_CHECK(cudaMalloc(&stream1_scratch.transformer_numeric_error,sizeof(std::uint32_t)));
        BEAM_CUDA_CHECK(cudaMemset(stream1_scratch.transformer_numeric_error,0,sizeof(std::uint32_t)));
    }
    TrackedSolutionPrefix tracked_solution;
#if BEAM_DEBUG_PATH_TRACE
    tracked_solution.initialize(cli_puzzle_id, host_initial, host_generators, host_zobrist, host_move_names);
    if (tracked_solution.enabled && tracked_solution.final_state_valid) {
        const Hash128 central_hash = hash_state(host_target, host_zobrist);
        const bool final_is_central = states_equal_storage(tracked_solution.final_state, host_target);
        const bool final_padding_zero = padding_is_zero(tracked_solution.final_state);
        const bool central_padding_zero = padding_is_zero(host_target);
        const bool final_hash_is_central = tracked_solution.final_hash == central_hash;
        const bool final_hash_in_solved_neighborhood =
            solved_neighborhood.suffix_by_hash.find(tracked_solution.final_hash) !=
            solved_neighborhood.suffix_by_hash.end();
        std::cout << "track_solution_host_check=1"
                  << " puzzle_id=" << cli_puzzle_id
                  << " final_is_central=" << (final_is_central ? 1 : 0)
                  << " final_padding_zero=" << (final_padding_zero ? 1 : 0)
                  << " central_padding_zero=" << (central_padding_zero ? 1 : 0)
                  << " final_hash_is_central=" << (final_hash_is_central ? 1 : 0)
                  << " final_hash_in_solved_neighborhood="
                  << (final_hash_in_solved_neighborhood ? 1 : 0)
                  << " final_hash_lo=" << tracked_solution.final_hash.lo
                  << " final_hash_hi=" << tracked_solution.final_hash.hi
                  << " central_hash_lo=" << central_hash.lo
                  << " central_hash_hi=" << central_hash.hi
                  << "\n";
    }
#endif
#if BEAM_ENABLE_DEBUG_LOGS
    std::size_t free_after_all_allocations = 0;
    std::size_t total_after_all_allocations = 0;
    BEAM_CUDA_CHECK(cudaMemGetInfo(&free_after_all_allocations, &total_after_all_allocations));
    std::cout << "gpu_free_after_all_allocations_bytes=" << free_after_all_allocations << "\n";
#endif

    DispatcherStreams streams;
    DispatcherEvents events;
    CudaGraphJobTemplates graphs;
    beam::native::ScopeExit dispatch_owner([&] {
        if (!startup_overhead && std::uncaught_exceptions()) nccl_runtime.abort();
        cudaDeviceSynchronize();
        destroy_cuda_graph_job_templates(graphs);
        destroy_dispatcher_events(events);
        destroy_dispatcher_streams(streams);
    });
    create_dispatcher_streams(streams);
    create_dispatcher_events(events);
    std::cout << "stream1_mode=" << (stream1_uniform_score ? "uniform" : "model") << "\n";
    std::cout << "stream1_executor=" << stream1_executor << "\n";
    const std::uint64_t runtime_ring_slot_physical_jobs =
        static_cast<std::uint64_t>(config.ring_count) * plan.derived.ring_slot_count;
    std::cout << "runtime_ring_count=" << config.ring_count << "\n";
    std::cout << "runtime_ring_slot_count=" << plan.derived.ring_slot_count << "\n";
    const char* ring_graph_execs_per_lane_requested = std::getenv("BEAM_RING_GRAPH_EXECS_PER_LANE");
    const char* ring_graph_debug_sync = std::getenv("BEAM_DEBUG_RING_GRAPH_SYNC");
    std::cout << "runtime_ring_slot_physical_jobs=" << runtime_ring_slot_physical_jobs << "\n";
    std::cout << "runtime_ring_graph_execs_per_lane_requested="
              << (ring_graph_execs_per_lane_requested == nullptr ? "" : ring_graph_execs_per_lane_requested) << "\n";
    std::cout << "runtime_ring_graph_debug_sync="
              << (ring_graph_debug_sync == nullptr ? "" : ring_graph_debug_sync) << "\n";
    std::cout << "stream1_backend="
              << (stream1_model.backend == STREAM1_BACKEND_PIECE_TRANSFORMER ? "piece_transformer" : "mlp") << "\n";
    if (stream1_model.backend == STREAM1_BACKEND_PIECE_TRANSFORMER) {
        std::cout << "stream1_transformer_micro=" << stream1_transformer_micro << "\n";
        std::cout << "stream1_transformer_dims"
                  << " seq_len=" << stream1_model.seq_len
                  << " d_model=" << stream1_model.d_model
                  << " nhead=" << stream1_model.nhead
                  << " head_dim=" << stream1_model.head_dim
                  << " layers=" << stream1_model.transformer_layers
                  << " ff_dim=" << stream1_model.ff_dim
                  << " output_dim=" << stream1_model.output_dim
                  << "\n";
        const char* block51_env = std::getenv("BEAM_STREAM1_TRANSFORMER_BLOCK51");
        const char* final_cls_env = std::getenv("BEAM_STREAM1_TRANSFORMER_FINAL_CLS_ONLY");
        const char* final_cls_attention_env = std::getenv("BEAM_STREAM1_TRANSFORMER_FINAL_CLS_ATTENTION");
        const char* fused_input_layernorm_env =
            std::getenv("BEAM_STREAM1_TRANSFORMER_FUSED_INPUT_LAYERNORM");
        std::cout << "stream1_transformer_block51="
                  << (block51_env != nullptr && std::strcmp(block51_env, "1") == 0 ? 1 : 0)
                  << " raw=" << (block51_env == nullptr ? "" : block51_env) << "\n";
        std::cout << "stream1_transformer_final_cls_only="
                  << (final_cls_env != nullptr && std::strcmp(final_cls_env, "1") == 0 ? 1 : 0)
                  << " raw=" << (final_cls_env == nullptr ? "" : final_cls_env) << "\n";
        std::cout << "stream1_transformer_final_cls_attention="
                  << (final_cls_attention_env != nullptr && std::strcmp(final_cls_attention_env, "1") == 0 ? 1 : 0)
                  << " raw=" << (final_cls_attention_env == nullptr ? "" : final_cls_attention_env) << "\n";
        std::cout << "stream1_transformer_fused_input_layernorm="
                  << (fused_input_layernorm_env != nullptr &&
                              std::strcmp(fused_input_layernorm_env, "1") == 0
                          ? 1
                          : 0)
                  << " raw="
                  << (fused_input_layernorm_env == nullptr ? "" : fused_input_layernorm_env)
                  << "\n";
    }

    DispatcherNetwork network{};
    network.uniform_score = stream1_uniform_score;
    if (use_libtorch_stream1_executor) {
        network.backend = DispatcherStream1Backend::PieceTransformer;
    } else if (stream1_model.backend == STREAM1_BACKEND_MLP) {
        const Stream1NetworkDims dims = stream1_weights::network_dims(stream1_model);
        network.backend = DispatcherStream1Backend::Mlp;
        network.mlp_view = Stream1NetworkView{
            device_weights.input_weight,
            device_weights.input_bias,
            device_weights.input_ln_gamma,
            device_weights.input_ln_beta,
            device_weights.hidden_weight,
            device_weights.hidden_bias,
            device_weights.hidden_ln_gamma,
            device_weights.hidden_ln_beta,
            reinterpret_cast<const half* const*>(device_weights.residual_fc1_weight_table),
            reinterpret_cast<const half* const*>(device_weights.residual_fc1_bias_table),
            reinterpret_cast<const half* const*>(device_weights.residual_fc1_ln_gamma_table),
            reinterpret_cast<const half* const*>(device_weights.residual_fc1_ln_beta_table),
            reinterpret_cast<const half* const*>(device_weights.residual_fc2_weight_table),
            reinterpret_cast<const half* const*>(device_weights.residual_fc2_bias_table),
            reinterpret_cast<const half* const*>(device_weights.residual_fc2_ln_gamma_table),
            reinterpret_cast<const half* const*>(device_weights.residual_fc2_ln_beta_table),
            device_weights.output_weight,
            device_weights.output_bias,
            dims};
        network.mlp_view.pack_folded_rows = folded_projection_for_rank(rank, world_size, config.b_micro);
        auto group = folded_rows_per_block(dims.hidden1, network.mlp_view.pack_folded_rows);
        if (cold_projection) {
            const auto schedule = folded_schedule(projection_caps, dims.hidden1, config.b_micro,
                                                   stream1_rows_per_parent(stream1_model));
            group = schedule.rows;
            network.mlp_view.pack_folded_rows = group > 1U;
            network.mlp_view.folded_group = group;
            std::cout << "projection_residency rank=" << rank << " parents=" << config.b_micro
                      << " rows=" << group << " sms=" << projection_caps.sms
                      << " active_blocks=" << projection_caps.active[group]
                      << " reference_blocks=" << projection_caps.active[1]
                      << " waves=" << schedule.waves << " hot_warps=" << schedule.hot_warps
                      << " parent_loads=" << schedule.parent_loads << "\n";
        }
        std::cout << "STREAM1_FOLDED_ROWS_PER_BLOCK=" << group << "\n";
        network.mlp_scratch_lanes.reserve(config.inference_parallelism);
        for (std::uint32_t lane = 0; lane < config.inference_parallelism; ++lane) {
            network.mlp_scratch_lanes.push_back(
                stream1_weights::mlp_scratch_view(stream1_scratch, stream1_model, config.b_micro, lane));
        }
    } else if (stream1_model.backend == STREAM1_BACKEND_PIECE_TRANSFORMER) {
        network.backend = DispatcherStream1Backend::PieceTransformer;
        network.transformer_view = transformer_execution_contract
            ? transformer_execution_contract->network() : transformer_view_holder.view;
        network.transformer_policy_snapshot = transformer_execution_contract
            ? &transformer_execution_contract->policies() : &transformer_launch_policies;
        network.transformer_execution_contract = transformer_execution_contract
            ? &*transformer_execution_contract : nullptr;
        std::cout << "stream1_loaded_view=";
        write_stream1_loaded_view_inventory(std::cout, network.transformer_view);
        std::cout << '\n';
        int shape_device = 0;
        cudaDeviceProp shape_properties{};
        BEAM_CUDA_CHECK(cudaGetDevice(&shape_device));
        BEAM_CUDA_CHECK(cudaGetDeviceProperties(&shape_properties, shape_device));
        std::cout << "stream1_execution_shape=";
        write_stream1_execution_shape(std::cout, config.b_micro, stream1_transformer_micro,
            config.inference_parallelism, shape_device,
            shape_properties.major * 10 + shape_properties.minor);
        std::cout << '\n';
        std::cout << "stream1_device_identity=";
        write_stream1_device_identity(std::cout, shape_device,
            shape_properties.major * 10 + shape_properties.minor, shape_properties.uuid.bytes);
        std::cout << '\n';
        network.transformer_micro = stream1_transformer_micro;
        network.transformer_scratch_lanes.reserve(config.inference_parallelism);
        for (std::uint32_t lane = 0; lane < config.inference_parallelism; ++lane) {
            network.transformer_scratch_lanes.push_back(
                stream1_weights::transformer_scratch_view(stream1_scratch, stream1_model, stream1_transformer_micro, lane));
        }
    } else {
        throw std::runtime_error("unsupported Stream1 backend in production runner");
    }
    DispatcherDeviceTables tables{generators, central_state, zobrist};
    // A ball lookup is provisional. Keep issuing parents until this depth
    // drains so that a rejected hash hit can resume ordinary finalization.
    const bool first_goal = !solve_bucket_mode && !repair_resident_mode &&
                            !benchmark_grow_steps && benchmark_frontier.empty();
    const bool provisional_ball = first_goal && solved_neighborhood.enabled();
    const bool canonical_goal = first_goal && stream2_suffix.enabled() &&
                                env_bool("BEAM_CANONICAL_GOAL_SUFFIX", false);
    Stream2SolvedBuffers solved{
        memory.solved_flag,
        memory.stop_flag,
        memory.solved_count,
        memory.solved_overflow,
        memory.solved_meta_list,
        memory.solved_depth_list,
        config.solved_result_capacity,
        memory.current_depth,
        solved_neighborhood.device_table(),
        stream2_suffix.device_table(),
        memory.solved_suffix_list,
        (solve_bucket_mode || provisional_ball) ? 0U : 1U};
    solved.changes = stream2_delta;
    solved.central_hash = hash_state(host_target, host_zobrist);
    std::cout << "STREAM2_SHARE_PARENT_HASH=" << (stream2_delta ? 1 : 0) << "\n";
    const auto free_at_boundary = [] {
        std::size_t available=0, total=0;
        BEAM_CUDA_CHECK(cudaDeviceSynchronize());
        BEAM_CUDA_CHECK(cudaMemGetInfo(&available, &total));
        return available;
    };
    const bool observing_torch = startup_overhead && use_libtorch_stream1_executor;
    const auto free_before_launcher = observing_torch ? free_at_boundary() : 0ULL;
    const bool skip_native_ring_slot_templates = use_libtorch_stream1_executor || use_native_eager_stream1_executor;
#if BEAM_HAS_LIBTORCH_STREAM1
    std::unique_ptr<stream1_libtorch::RingSlotLauncher> libtorch_stream1_launcher;
#endif
    NativeEagerRingSlotLauncherState native_eager_launcher_state;
    DispatcherRingSlotLauncher native_eager_ring_slot_launcher{};
    const DispatcherRingSlotLauncher* ring_slot_launcher = nullptr;
    if (use_libtorch_stream1_executor) {
#if BEAM_HAS_LIBTORCH_STREAM1
        stream1_libtorch::RingSlotLauncherConfig launcher_config{};
        launcher_config.weight_dir = weight_dir;
        launcher_config.identify_scorer = identify_scorer && !startup_overhead;
        launcher_config.common_cutlass = common_cutlass;
        launcher_config.ensemble_manifest = ensemble_manifest;
        if (blend_dir.empty()) launcher_config.model_manifest = model_manifest;
        launcher_config.blend_dir = blend_dir;
        launcher_config.numeric_error = stream1_scratch.transformer_numeric_error;
        launcher_config.device_index = static_cast<int>(device_local_rank);
        launcher_config.inference_parallelism = config.inference_parallelism;
        launcher_config.local_rank = config.local_rank;
        launcher_config.b_micro = config.b_micro;
        launcher_config.move_count = static_cast<std::uint32_t>(MOVE_COUNT);
        launcher_config.current_frontier_states = memory.current_frontier_states;
        launcher_config.frontier_logical_to_physical = memory.frontier_logical_to_physical;
        launcher_config.frontier_gather_scratch = frontier_gather;
        launcher_config.parent_base = memory.streams.parent_base;
        launcher_config.count = memory.streams.count;
        launcher_config.score_ring = memory.streams.score_ring;
        launcher_config.hash_ring = memory.streams.hash_ring;
        launcher_config.generators = generators;
        launcher_config.central_state = central_state;
        launcher_config.zobrist = zobrist;
        launcher_config.solved = solved;
        libtorch_stream1_launcher = std::make_unique<stream1_libtorch::RingSlotLauncher>(std::move(launcher_config));
        ring_slot_launcher = &libtorch_stream1_launcher->dispatcher_launcher();
#else
        throw std::runtime_error("internal build error: LibTorch Stream1 executor selected without BEAM_HAS_LIBTORCH_STREAM1");
#endif
    }
    if (use_native_eager_stream1_executor) {
        native_eager_launcher_state.memory = &memory;
        native_eager_launcher_state.tables = tables;
        native_eager_launcher_state.network = &network;
        native_eager_launcher_state.solved = solved;
        native_eager_launcher_state.config = config;
        native_eager_launcher_state.reset_events(config.inference_parallelism);
        native_eager_ring_slot_launcher.launch = &launch_native_eager_ring_slot;
        native_eager_ring_slot_launcher.user = &native_eager_launcher_state;
        native_eager_ring_slot_launcher.name = "native_eager";
        ring_slot_launcher = &native_eager_ring_slot_launcher;
    }
    const auto free_after_launcher = observing_torch ? free_at_boundary() : 0ULL;
    instantiate_cuda_graph_job_templates(
        plan,
        memory,
        tables,
        network,
        solved,
        streams,
        events,
        graphs,
        skip_native_ring_slot_templates);
    if (startup_overhead) {
        // Upload the actual executable set. This includes the instantiated
        // sort lanes and the active ring window, and never launches a layer.
        for (const auto* pool : {&graphs.ring_slot_execs, &graphs.stream3_ring_execs,
                                 &graphs.stream4_shard_execs})
            for (auto exec : *pool)
                if (exec) BEAM_CUDA_CHECK(cudaGraphUpload(exec, streams.stream3));
        // Include the actual page-locked mappings in the device high-water
        // mark. Their host byte count is not a device reserve. Do not create
        // files, a history writer or storage for completed depths.
        (void)check_before_pin(plan, true);
        CpuCandidateHistory copy_slots;
        if (request_compact)
            copy_slots.gpu_layout = HistoryBackpointerLayout::select(plan.frontier_states, world_size, MOVE_COUNT);
        copy_slots.initialize_copy_slots(static_cast<std::uint32_t>(plan.frontier_states),
            history_slot_count, env_u32("BEAM_PROFILE_HISTORY_COPY", 0) != 0);
        if (config.direct_ordinal) {
            // This path has no request sort. Load the kernels in the same
            // context before pricing startup, without entering NCCL.
            prepare_ordinal_kernels();
        } else if (world_size > 1U) {
            // Finalization is outside the captured graphs. Touch its short
            // and largest permitted transactions in the disposable arena.
            // Neither branch reads a frontier or enters a collective.
            auto& f = memory.final;
            const auto count = static_cast<std::uint32_t>(plan.final_materialize_exchange_capacity);
            auto stream = streams.stream3;
            BEAM_CUDA_CHECK(cudaMemsetAsync(f.final_mat_key_a, 0, sizeof(std::uint32_t) * count, stream));
            BEAM_CUDA_CHECK(cudaMemsetAsync(f.final_mat_request_b, 0, sizeof(FinalRequest) * count, stream));
            if (collective.final_placement_control) {
                const final_placement::Span span{1U, 0U};
                auto* spans = reinterpret_cast<final_placement::Span*>(collective.final_placement_control);
                BEAM_CUDA_CHECK(cudaMemsetAsync(f.final_mat_request_a, 0, sizeof(FinalRequest), stream));
                BEAM_CUDA_CHECK(cudaMemcpyAsync(spans, &span, sizeof(span), cudaMemcpyHostToDevice, stream));
                final_index_targets_cuda(f.final_mat_request_a, 1U, spans, 1U, f.final_mat_key_a,
                                         f.final_mat_request_b, stream);
                BEAM_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            auto touch_sort = [&](std::uint32_t n) {
                final_sort_requests_by_key_cuda(f.final_mat_key_a, f.final_mat_key_b,
                    f.final_mat_request_b, f.final_mat_request_a, n, f.final_mat_cub_temp,
                    f.final_mat_cub_temp_bytes, stream);
            };
            touch_sort(1U);
            if (count > 1U) touch_sort(count);
        }
        std::uint64_t before_score = 0, released_peak = 0;
#if BEAM_HAS_LIBTORCH_STREAM1
        if (cold_torch) {
            // Every lane reads the same legal root. Even ranks without the
            // first live parent must exercise the selected scorer and size.
            const auto count = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(plan.frontier_states, config.b_micro));
            auto* base = memory.current_frontier_states;
            BEAM_CUDA_CHECK(cudaMemcpy(base, &host_initial, sizeof(State128), cudaMemcpyHostToDevice));
            if (memory.frontier_logical_to_physical) {
                BEAM_CUDA_CHECK(cudaMemset(memory.frontier_logical_to_physical, 0,
                                          sizeof(std::uint32_t) * count));
            } else {
                for (std::uint32_t filled = 1; filled < count;) {
                    const auto n = std::min(filled, count - filled);
                    BEAM_CUDA_CHECK(cudaMemcpy(base + filled, base, n * sizeof(State128),
                                               cudaMemcpyDeviceToDevice));
                    filled += n;
                }
            }
            before_score = free_at_boundary();
            ++cold_forwards;
            released_peak = libtorch_stream1_launcher->observe_forward(streams, count);
        }
#endif
        const auto after_upload = free_at_boundary();
        const auto forward_growth = before_score > after_upload ? before_score - after_upload : 0;
        cold_reserved_growth = std::max<std::uint64_t>(cold_reserved_growth, forward_growth + released_peak);
        *startup_overhead = startup_footprint(rank_free_at_startup, after_upload,
            config_build.estimated_required_device_bytes, rank_free_at_startup - free_before,
            free_before_launcher, free_after_launcher, forward_growth, released_peak);
        return 0;
    }
    // Never enter this collective from a per-rank setup trial: another
    // rank can run out of memory before constructing a launcher. The live
    // scorer covers the whole resident session and precedes its first job.
    if (identify_scorer) {
        auto loaded = host_weights.loaded_scorer;
#if BEAM_HAS_LIBTORCH_STREAM1
        if (use_libtorch_stream1_executor)
            loaded = libtorch_stream1_launcher->scorer_identity();
#endif
        scorer::agree(votes, score_mode, loaded);
        std::cout << "cluster_scorer_agreed=1" << std::endl;
    }
    std::cout << "runtime_ring_slot_graph_windowed=" << (graphs.ring_slot_windowed ? 1 : 0) << "\n";
    std::cout << "runtime_ring_slot_graph_window_rings=" << graphs.ring_slot_window_rings << "\n";
    std::cout << "runtime_ring_slot_graph_window_jobs=" << graphs.ring_slot_window_jobs << "\n";
    std::cout << "runtime_ring_slot_graph_physical_jobs=" << graphs.ring_slot_physical_jobs << "\n";
#if BEAM_ENABLE_DEBUG_LOGS
    std::cout << "runner_phase=graphs_instantiated\n";
#endif

    if (!repair_resident_mode) {
        RepairTask task;
        task.repair_id = cli_puzzle_id;
        task.solution_job_id = cli_puzzle_id;
        task.puzzle_id = cli_puzzle_id;
        task.depth_limit = cli_depth_limit;
        task.start_state = host_initial;
        task.target_state = host_target;
        repair_tasks.push_back(std::move(task));
    }
    const std::filesystem::path repair_result_path =
        env_path("BEAM_REPAIR_RESULT_TSV", "test_results/repair_resident_segments.tsv");
    std::ofstream repair_result;
    if (repair_resident_mode && rank == 0U) {
        const std::filesystem::path parent = repair_result_path.parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
        repair_result.open(repair_result_path, std::ios::out | std::ios::trunc);
        if (!repair_result) {
            throw std::runtime_error("cannot open repair result tsv: " + repair_result_path.string());
        }
        repair_result
            << "solution_job_id\trepair_id\tpuzzle_id\tstart_step\ttarget_step\told_segment_len"
            << "\tsegment_solved\tsegment_len\tsegment_delta\tsegment_path\tprefix_path\tsuffix_path\n";
    }
    const std::size_t repair_k1_prefetch_tasks =
        repair_resident_mode ? static_cast<std::size_t>(env_u64("BEAM_REPAIR_K1_PREFETCH_TASKS", 10)) : 0U;
    std::unique_ptr<RepairSolvedNeighborhoodPrefetch> repair_k1_prefetch;
    if (repair_resident_mode && repair_k1_prefetch_tasks != 0U && repair_tasks.size() > 1U) {
        repair_k1_prefetch = std::make_unique<RepairSolvedNeighborhoodPrefetch>(
            repair_tasks,
            host_generators,
            host_zobrist,
            solved_neighborhood.bucket_count,
            1U,
            repair_k1_prefetch_tasks);
        std::cout << "repair_k1_prefetch_tasks=" << repair_k1_prefetch_tasks << "\n";
    }

    beam::resident::Mailbox resident(env_path("BEAM_SESSION_DIR", ""),rank);
    if(resident.enabled() && (repair_resident_mode || !benchmark_frontier.empty()))
        throw std::runtime_error("resident session cannot combine with repair/fixture modes");
    for (std::size_t task_index = 0; resident.enabled() || task_index < repair_tasks.size(); ++task_index) {
    RepairTask resident_task;
    if(resident.enabled()) {
        nlohmann::json request;
        if(!resident.next(task_index,request)) break;
        resident_task=repair_tasks.front();
        const auto values=request.at("start").get<std::vector<int>>();
        if(values.size()!=STATE_LEN) throw std::runtime_error("resident state length mismatch");
        resident_task.start_state=State128{};
        for(std::size_t i=0;i<values.size();++i) {
            if(values[i]<0 || values[i]>=static_cast<int>(stream1_model.num_classes))
                throw std::runtime_error("resident state value outside model alphabet");
            resident_task.start_state.v[i]=static_cast<std::uint8_t>(values[i]);
        }
        beam::input::validate_state(resident_task.start_state,host_central,stream1_model.num_classes,"resident_initial_state");
        const auto directory=std::filesystem::path(request.at("run_dir").get<std::string>());
        std::filesystem::current_path(directory);
        std::filesystem::create_directories(directory/"test_results");
#if defined(__linux__)
        setenv("BEAM_HISTORY_DIR",(directory/"history").c_str(),1);
        setenv("BEAM_HISTORY_DISK_PATH",(directory/"history").c_str(),1);
#endif
        std::cout << "GLOBAL_BEAM_WIDTH_EFFECTIVE=" << plan.derived.global_beam_width_effective << "\n";
        if(stream1_scratch.transformer_numeric_error)
            BEAM_CUDA_CHECK(cudaMemset(stream1_scratch.transformer_numeric_error,0,sizeof(std::uint32_t)));
    }
    std::ofstream solve_bucket_result;
    if (solve_bucket_mode && rank == 0U) {
        const std::filesystem::path parent = solve_bucket_result_path.parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
        solve_bucket_result.open(solve_bucket_result_path, std::ios::out | std::ios::trunc);
        if (!solve_bucket_result) {
            throw std::runtime_error("cannot open solve bucket result tsv: " + solve_bucket_result_path.string());
        }
        solve_bucket_result
            << "puzzle_id\tdepth_index\tfound_depth\ttotal_depth\tknown_length\tdelta"
            << "\towner_rank\tsolution_path\n";
    }
    const RepairTask& repair_task = resident.enabled()?resident_task:repair_tasks[task_index];
    const std::uint64_t puzzle_id = repair_task.repair_id;
    const std::uint32_t depth_limit = repair_task.depth_limit;
    host_initial = repair_task.start_state;
    host_target = repair_task.target_state;
    // Bind to the active root after any resident task change. An
    // arbitrary injected frontier need not lie in its reachable set.
    const auto identity_started = std::chrono::steady_clock::now();
    const auto proof = benchmark_frontier.empty()
        ? state_identity::certify(host_initial, host_generators, host_zobrist)
        : state_identity::Certificate{false, 0, 0};
    std::cout << "state_identity rank=" << rank << " status="
              << (proof.injective ? "affine_injective" : "hash128_unproven") << "\n";
    std::cout << "state_identity_rank=" << proof.rank
              << "\nstate_identity_images=" << proof.images
              << "\nstate_identity_seconds="
              << std::chrono::duration<double>(std::chrono::steady_clock::now()-identity_started).count()
              << "\n";
    if (task_index != 0U && !resident.enabled()) {
        HostSolvedNeighborhood next_solved_neighborhood =
            repair_k1_prefetch
                ? repair_k1_prefetch->take(task_index)
                : build_solved_neighborhood_host(
                host_target,
                host_generators,
                host_zobrist,
                solved_neighborhood.bucket_count);
        solved_neighborhood.overwrite_from_host_same_shape(std::move(next_solved_neighborhood));
    }
    reset_static_memory_for_task(plan, memory, host_initial, central_state, host_target, rank);
    if (repair_resident_mode) {
        std::cout << "repair_segment_start"
                  << " task_index=" << task_index
                  << " repair_id=" << repair_task.repair_id
                  << " solution_job_id=" << repair_task.solution_job_id
                  << " puzzle_id=" << repair_task.puzzle_id
                  << " start_step=" << repair_task.start_step
                  << " target_step=" << repair_task.target_step
                  << " old_segment_len=" << repair_task.old_segment_len
                  << " depth_limit=" << depth_limit
                  << "\n";
    }

    const auto start = std::chrono::steady_clock::now();
    CpuCandidateHistory history;
    const PredictStatsConfig predict_stats = predict_stats_config_from_env(rank, device_local_rank);
    const std::uint32_t history_worker_count = env_u32("BEAM_HISTORY_WORKERS", 1);
    const std::uint64_t history_ram_budget_total = native_history_ram;
    const std::uint64_t history_disk_budget_total = env_u64("BEAM_HISTORY_DISK_BYTES", 0);
    const std::uint64_t history_ram_budget_per_rank =
        placement.node_share(history_ram_budget_total);
    const std::uint64_t history_disk_budget_per_rank =
        history_disk_budget_total == 0ULL ? 0ULL : history_disk_budget_total / static_cast<std::uint64_t>(world_size);
    const std::filesystem::path history_disk_root =
        env_path("BEAM_HISTORY_DISK_PATH", "").empty()
            ? std::filesystem::path{}
            : env_path("BEAM_HISTORY_DISK_PATH", "");
    const std::uint32_t depth_log_every = env_u32("BEAM_DEPTH_LOG_EVERY", 1);
    if (!grow_copy_only) history.dir = make_history_dir(puzzle_id, depth_limit, beam, rank, world_size);
    const std::filesystem::path history_disk_path =
        history_disk_root.empty()
            ? std::filesystem::path{}
            : history_disk_root / ("rank_" + std::to_string(rank) + "_history_static_arena.bin");
    const bool profile_history = env_u32("BEAM_PROFILE_HISTORY_COPY", 0) != 0;
    bool compact_history = request_compact && predict_stats.verbose == 0;
#if BEAM_DEBUG_PATH_TRACE
    compact_history = compact_history && !tracked_solution.enabled;
#endif
    const auto host_check = check_before_pin(plan, false);
    std::cout << "native_host_memory_available_bytes=" << host_check.available
              << " native_host_memory_history_budget=" << history_ram_budget_total
              << " native_host_memory_headroom=" << host_check.headroom
              << " history_rank_required_bytes=" << host_check.rank_required
              << " history_rank_pinned_bytes=" << host_check.rank_pinned
              << " history_rank_staging_bytes=" << host_check.rank_staging
              << " history_shared_required_bytes=" << host_check.required << '\n';
    if (history_mode == CandidateHistoryMode::Ram) {
        const auto pruning = world_size != 1U ? history_host::Pruning::None :
            history.rust_history ? history_host::Pruning::Rust : history_host::Pruning::Cpp;
        const auto upper = history_host::growth(cohort.layout(rank, plan.frontier_states, MOVE_COUNT),
            depth_limit, MOVE_COUNT, benchmark_frontier.empty() ? 1ULL : plan.frontier_states, pruning,
            history_worker_count);
        std::cout << "history_retained_upper_bytes=" << upper.retained_upper_bytes
                  << " history_prune_scratch_upper_bytes=" << upper.prune_scratch_upper_bytes
                  << " history_bound_overflow=" << upper.saturated << '\n';
    }
    history.initialize(
        history_mode,
        static_cast<std::uint32_t>(plan.frontier_states),
        history_slot_count,
        history_worker_count,
        depth_limit,
        solved_neighborhood.radius,
        stream2_suffix.radius,
        history_ram_budget_per_rank,
        history_disk_budget_per_rank,
        history_disk_path,
        compact_history ? HistoryBackpointerLayout::select(plan.frontier_states, world_size, MOVE_COUNT)
                        : HistoryBackpointerLayout{},
        profile_history, world_size);
    if (world_size > 1U) {
        history.prune_enabled = false;
        const auto layout = history.gpu_layout;
        if (layout.entry_bytes() > plan.final_history_entry_bytes ||
            (plan.config.compact_history_storage && layout.entry_bytes() != plan.final_history_entry_bytes))
            throw std::runtime_error("deployed history format differs from the planned receiver");
        std::cout << "FINAL_HISTORY_RECORD_BYTES="
                  << (direct_history && layout.is_compact() ? layout.entry_bytes() : sizeof(FinalHistoryRecord)) << '\n';
    }
#if BEAM_ENABLE_DEBUG_LOGS
    std::cout << "candidate_history_dir=" << history.dir.string() << "\n";
    std::cout << "candidate_history_mode=" << history_mode_name(history.mode) << "\n";
    std::cout << "candidate_history_prune_enabled=" << (history.prune_enabled ? 1 : 0) << "\n";
    std::cout << "candidate_history_slots=" << history_slot_count << "\n";
    std::cout << "candidate_history_workers=" << history_worker_count << "\n";
    std::cout << "candidate_history_ram_budget_total=" << history_ram_budget_total << "\n";
    std::cout << "candidate_history_disk_budget_total=" << history_disk_budget_total << "\n";
    std::cout << "candidate_history_ram_budget_per_rank=" << history_ram_budget_per_rank << "\n";
    std::cout << "candidate_history_disk_budget_per_rank=" << history_disk_budget_per_rank << "\n";
    std::cout << "candidate_history_gpu_record_bytes=" << history.gpu_entry_bytes() << "\n";
    std::cout << "candidate_history_pinned_slot_bytes=" << history.bytes_pinned_slots << "\n";
    std::cout << "candidate_history_slot_staging_bytes=" << history.bytes_slot_staging << "\n";
    std::cout << "candidate_history_static_ram_arena_bytes=" << history.bytes_static_ram_arena << "\n";
    std::cout << "candidate_history_static_disk_arena_bytes=" << history.bytes_static_disk_arena << "\n";
    std::cout << "candidate_history_budget_formula=all_expansion_depths_fixed_reservations\n";
    std::cout << "candidate_history_ram_reserved_entries=" << history.static_plan.ram_reserved_entries << "\n";
    std::cout << "candidate_history_disk_reserved_entries=" << history.static_plan.disk_reserved_entries << "\n";
    std::cout << "candidate_history_prefull_estimator=move_count_upper_bound\n";
    std::cout << "candidate_history_effective_depth=" << history.budget_estimate.effective_depth << "\n";
    std::cout << "candidate_history_target_beam_depth="
              << history.budget_estimate.target_beam_depth << "\n";
    std::cout << "candidate_history_states_before_target_beam="
              << history.budget_estimate.states_before_target_beam << "\n";
    std::cout << "candidate_history_required_entries="
              << history.budget_estimate.required_entries << "\n";
    std::cout << "candidate_history_required_bytes=" << history.history_required_bytes << "\n";
    if (!history.static_disk_path.empty()) {
        std::cout << "candidate_history_static_disk_path=" << history.static_disk_path.string() << "\n";
    }
#endif
    if (predict_stats.verbose != 0U) {
        std::cout << "predict_stats_enabled=1"
                  << " verbose=" << predict_stats.verbose
                  << " source=stream3_score_ring"
                  << " jsonl_path="
                  << (predict_stats.jsonl_path.empty() ? "" : predict_stats.jsonl_path.string())
                  << "\n";
    }
    const std::uint64_t benchmark_parent_count =
        logical_rank_frontier(plan.derived.global_beam_width_effective, world_size, rank);
    const auto load_benchmark_frontier = [&] {
        const auto count = benchmark::load_frontier(
            benchmark_frontier, memory.current_frontier_states, benchmark_parent_count, stream1_model.num_classes);
        if (memory.frontier_logical_to_physical != nullptr) {
            initialize_frontier_identity_cuda(
                memory.frontier_logical_to_physical, static_cast<std::uint32_t>(count), nullptr);
            BEAM_CUDA_CHECK(cudaStreamSynchronize(nullptr));
            memory.frontier_slots_initialized = false;
        }
        return count;
    };
    std::uint64_t frontier_size = rank == 0U ? 1ULL : 0ULL;
    if(!benchmark_frontier.empty()) {
        frontier_size = load_benchmark_frontier();
        if(world_size>1U) {
            require_nccl(ncclAllReduce(stream1_scratch.transformer_numeric_error,stream1_scratch.transformer_numeric_error,1,ncclUint32,ncclMax,nccl_runtime.comm,streams.stream5),"benchmark ready barrier");
            BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));
        }
        std::cout << "benchmark_full_frontier=1 parents=" << frontier_size
                  << " transformer_only=" << env_bool("BEAM_BENCHMARK_TRANSFORMER_ONLY",false) << "\n";
    }
    [[maybe_unused]] std::uint64_t last_final_frontier_size = frontier_size;
    [[maybe_unused]] std::uint32_t last_final_threshold = UINT32_THRESHOLD_MAX;
    std::uint64_t total_threshold_updates = 0;
    std::uint32_t completed_depths = 0;
    std::uint32_t calibration_saturated_steps = 0;
    bool calibration_goal_hit = false;
    if (grow_copy_only) std::cout << "calibration_history=copy_slots" << std::endl;
    bool calibration_global_full = plan.derived.global_beam_width_effective == 1ULL;
    bool solution_found = false;
    std::string task_solution_path;
    std::int64_t task_solution_length = -1;
    std::uint64_t solve_bucket_record_count = 0ULL;
    std::map<std::uint64_t, std::uint64_t> solve_bucket_counts_by_length;
    std::set<std::string> solve_bucket_unique_paths;
    bool solve_bucket_found_any = false;
    std::uint32_t solve_bucket_first_found_depth_index = 0;
    beam::native::DepthControlBridge depth_control;
    for (std::uint32_t depth = 0; depth < depth_limit; ++depth) {
        beam::native::cancellation_point();
        if(!benchmark_frontier.empty() && depth>0) {
            // Repeat the exact admitted fixture outside the timed depth. Normal
            // searches never enter this branch; native per-depth resets remain
            // responsible for thresholds, buffers and service counters.
            frontier_size = load_benchmark_frontier();
            if(world_size>1U) {
                require_nccl(ncclAllReduce(stream1_scratch.transformer_numeric_error,
                    stream1_scratch.transformer_numeric_error,1,ncclUint32,ncclMax,
                    nccl_runtime.comm,streams.stream5),"calibration fixture ready barrier");
                BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));
            }
        }
        const std::uint32_t current_solution_depth = depth + 1U;
        BEAM_CUDA_CHECK(cudaMemcpy(
            memory.current_depth,
            &current_solution_depth,
            sizeof(current_solution_depth),
            cudaMemcpyHostToDevice));
        const bool runtime_depth_timing=env_bool("BEAM_RUNTIME_DEPTH_TIMING",false);
        if(runtime_depth_timing) std::cout << "runtime_depth_start=" << depth
            << " frontier_size=" << frontier_size << std::endl;
        const auto calibration_input_parents = frontier_size;
        const bool calibration_input_full = calibration_global_full;
        const auto depth_start = std::chrono::steady_clock::now();
        history.pump_completed(false);
        [[maybe_unused]] const bool emit_depth_log = (depth_log_every != 0U) && ((depth % depth_log_every) == 0U);
#if BEAM_ENABLE_DEPTH_LOGS
        if (emit_depth_log) {
        std::cout << "depth_start=" << depth
                  << " frontier_size=" << frontier_size
                  << " depth_limit=" << depth_limit << "\n";
        }
#endif
        GeneratedTrackRequest generated_track_request{};
#if BEAM_DEBUG_PATH_TRACE
        generated_track_request = tracked_solution.generated_request_for_depth(depth);
#endif
        const DepthDispatchState state = run_depth_cuda_graphs(
            plan,
            memory,
            graphs,
            streams,
            frontier_size,
            generated_track_request,
            collective_ptr,
            ring_slot_launcher);
        if (!state.depth_drained) {
            throw std::runtime_error("depth did not drain");
        }
        if (stream1_scratch.transformer_numeric_error != nullptr) {
            if (world_size > 1U) {
                require_nccl(ncclAllReduce(stream1_scratch.transformer_numeric_error,
                    stream1_scratch.transformer_numeric_error, 1, ncclUint32, ncclMax,
                    nccl_runtime.comm, streams.stream5), "ncclAllReduce Stream1 numeric error");
                BEAM_CUDA_CHECK(cudaStreamSynchronize(streams.stream5));
            }
            std::uint32_t numeric_error = 0;
            BEAM_CUDA_CHECK(cudaMemcpy(&numeric_error, stream1_scratch.transformer_numeric_error,
                sizeof(numeric_error), cudaMemcpyDeviceToHost));
            if (numeric_error != 0U) {
                throw std::runtime_error("Stream1 produced a nonfinite Transformer score; result publication forbidden");
            }
        }
        std::vector<std::uint64_t> predict_score_hist;
        if (predict_stats.verbose != 0U) {
            predict_score_hist.resize(SCORE_BIN_COUNT);
            BEAM_CUDA_CHECK(cudaMemcpy(
                predict_score_hist.data(),
                memory.streams.stream3_score_hist,
                SCORE_BIN_COUNT * sizeof(std::uint64_t),
                cudaMemcpyDeviceToHost));
        }
#if BEAM_DEBUG_PATH_TRACE
        tracked_solution.log_generated(
            puzzle_id,
            depth,
            state.tracked_generated,
            host_move_names);
        tracked_solution.log_stream3(
            puzzle_id,
            depth,
            state.tracked_stream3,
            host_move_names);
#if BEAM_DEBUG_INFERENCE_TRACE
        log_stream1_move_score_comparison(
            puzzle_id,
            depth,
            tracked_solution,
            state.tracked_generated,
            host_weights,
            host_move_names);
#endif
        tracked_solution.log_stream4(
            puzzle_id,
            depth,
            state.tracked_stream4,
            state.tracked_stream4_events,
            host_move_names);
#endif
        total_threshold_updates += state.threshold_updates;
        ++completed_depths;

        const std::uint32_t global_solved_value = (solve_bucket_mode || provisional_ball)
            ? propagate_solved_flag(memory, streams, nccl_runtime.comm, world_size)
            : propagate_stop_flag(memory, streams, nccl_runtime.comm, world_size);
        std::uint32_t global_stop_value = solve_bucket_mode ? 0U : global_solved_value;
        // This isolated probe records a stop signal, never a solution.
        // All ranks have observed the same flag. No parent archive exists
        // from which to reconstruct or replay a path.
        if (grow_copy_only && global_stop_value != 0U) {
            calibration_goal_hit = true;
            break;
        }
        const SolvedPages solved_pages{
            global_solved_value != 0U ? read_solved_snapshot_header(memory) : SolvedSnapshotHeader{},
            solved, plan, memory, tables, streams.stream5, state.frontier_cursor, rank, current_solution_depth};
        SolvedSnapshot selected_solved_snapshot;
        if (global_stop_value && (provisional_ball || canonical_goal)) {
            std::exception_ptr error;
            try {
                if (provisional_ball && (state.stop_requested || state.frontier_cursor != frontier_size))
                    throw std::logic_error("provisional Stream2 hit interrupted a depth");
                selected_solved_snapshot = select_confirmed_first(
                    solved_pages, solved_neighborhood, stream2_suffix,
                    host_target, host_generators, host_zobrist, canonical_goal);
                if (!provisional_ball && solved_pages.header.found && !selected_solved_snapshot.found)
                    throw std::logic_error("exact Stream2 goal failed replay");
            } catch (...) {
                error = std::current_exception();
            }
            // A local verification failure must not leave peers entering
            // traceback. Max orders failure above a verified hit, then miss.
            constexpr std::uint32_t failed = 2;
            const auto vote = error ? failed : static_cast<std::uint32_t>(selected_solved_snapshot.found);
            global_stop_value = world_size == 1U ? vote :
                propagate_host_stop_value(vote, memory, streams, nccl_runtime.comm, world_size);
            if (global_stop_value == failed) {
                if (error) std::rethrow_exception(error);
                throw std::runtime_error("peer failed Stream2 goal verification");
            }
            if (!global_stop_value) reset_solved_buffers(memory);
        } else if (global_stop_value) {
            selected_solved_snapshot = select_from_pages(solved_pages, solved_neighborhood, stream2_suffix);
        }
        if (solve_bucket_mode) {
            if (global_solved_value != 0U) {
                history.finish_all();
            }
            std::optional<SolveBucketRecord> scan_cursor;
            bool scan_more = global_solved_value != 0U;
            std::uint64_t synchronized_accepted_count = 0ULL;
            while (true) {
                synchronized_accepted_count = synchronize_rank0_accepted_count(
                    solve_bucket_record_count,
                    memory,
                    streams,
                    nccl_runtime.comm,
                    world_size,
                    rank);
                if (!scan_more ||
                    (solve_bucket_max_solutions != 0ULL &&
                     synchronized_accepted_count >= solve_bucket_max_solutions)) {
                    break;
                }
                constexpr std::uint64_t max_selection_batch_records = SOLVE_GATHER_MAX_RECORDS;
                const std::uint64_t remaining = solve_bucket_max_solutions == 0ULL
                    ? max_selection_batch_records
                    : solve_bucket_max_solutions - synchronized_accepted_count;
                const std::size_t batch_limit = static_cast<std::size_t>(
                    std::min<std::uint64_t>(remaining, max_selection_batch_records));
                const SolveBucketRecordBatch batch =
                    gather_solve_bucket_record_batch_distributed(
                        solved_pages,
                        solved_neighborhood,
                        stream2_suffix,
                        plan,
                        memory,
                        streams,
                        nccl_runtime.comm,
                        world_size,
                        rank,
                        scan_cursor ? &*scan_cursor : nullptr,
                        batch_limit);
                if (batch.records.empty()) {
                    scan_more = false;
                    continue;
                }
                if (!solve_bucket_found_any) {
                    solve_bucket_found_any = true;
                    solve_bucket_first_found_depth_index = depth;
                }
                for (SolveBucketRecord record : batch.records) {
                    std::exception_ptr rank0_processing_exception;
                    ReconstructedSolution solution;
                    if (world_size > 1U) {
                        SolvedSnapshot local_record;
                        if (record.owner_rank == rank) {
                            local_record.found = true;
                            local_record.count = 1U;
                            local_record.meta.push_back(record.meta);
                            local_record.depth.push_back(record.found_depth);
                            local_record.suffix.push_back(record.suffix_id);
                        }
                        DistributedReconstructionResult distributed_solution =
                            reconstruct_solution_distributed(
                                history,
                                local_record,
                                solved_neighborhood,
                                stream2_suffix,
                                plan,
                                memory,
                                streams,
                                nccl_runtime.comm,
                                world_size,
                                rank);
                        if (!distributed_solution.has_solution) {
                            throw std::runtime_error(
                                "solve bucket reconstruction did not receive selected record");
                        }
                        if (distributed_solution.controller_rank) {
                            try {
                                solution = std::move(distributed_solution.solution);
                            } catch (...) {
                                rank0_processing_exception = std::current_exception();
                            }
                        }
                    } else {
                        solution = reconstruct_solution_from_history(
                            history,
                            record.meta,
                            record.found_depth);
                        append_solution_suffixes(
                            solution,
                            stream2_suffix,
                            record.suffix_id,
                            solved_neighborhood,
                            record.meta.hash);
                    }
                    if (rank == 0U && !rank0_processing_exception) {
                        try {
                            const State128 final_state =
                                apply_solution_moves(host_initial, solution.moves, host_generators);
                            const bool valid = states_equal_storage(final_state, host_target);
                            if (!valid) {
                                throw std::runtime_error(
                                    "solve bucket CPU solution validation failed");
                            }
                            record.path = moves_to_path_text(solution.moves, host_move_names);
                            record.total_depth = solution.moves.size();
                            const std::int64_t delta =
                                solve_bucket_known_length == 0U
                                    ? 0
                                    : static_cast<std::int64_t>(record.total_depth) -
                                          static_cast<std::int64_t>(solve_bucket_known_length);
                            const bool unique_record =
                                solve_bucket_unique_paths.insert(record.path).second;
                            const bool capacity_available =
                                solve_bucket_max_solutions == 0ULL ||
                                solve_bucket_record_count < solve_bucket_max_solutions;
                            if (unique_record && capacity_available) {
                                if (solve_bucket_result) {
                                    solve_bucket_result
                                        << repair_task.puzzle_id << '\t'
                                        << depth << '\t'
                                        << record.found_depth << '\t'
                                        << record.total_depth << '\t'
                                        << solve_bucket_known_length << '\t'
                                        << delta << '\t'
                                        << record.owner_rank << '\t'
                                        << record.path << '\n';
                                    solve_bucket_result.flush();
                                }
                                std::cout << "solve_bucket_solution=1"
                                          << " puzzle_id=" << repair_task.puzzle_id
                                          << " depth_index=" << depth
                                          << " found_depth=" << record.found_depth
                                          << " solution_length=" << record.total_depth
                                          << " owner_rank=" << record.owner_rank
                                          << " solution=" << record.path << "\n";
                                if (task_solution_length < 0 ||
                                    static_cast<std::int64_t>(record.total_depth) <
                                        task_solution_length) {
                                    task_solution_length =
                                        static_cast<std::int64_t>(record.total_depth);
                                    task_solution_path = record.path;
                                }
                                ++solve_bucket_record_count;
                                ++solve_bucket_counts_by_length[record.total_depth];
                            }
                        } catch (...) {
                            rank0_processing_exception = std::current_exception();
                        }
                    }
                    const std::uint32_t global_processing_error = propagate_host_stop_value(
                        rank0_processing_exception ? 1U : 0U,
                        memory,
                        streams,
                        nccl_runtime.comm,
                        world_size);
                    if (global_processing_error != 0U) {
                        if (rank == 0U && rank0_processing_exception) {
                            std::rethrow_exception(rank0_processing_exception);
                        }
                        throw std::runtime_error(
                            "rank 0 solve bucket record processing failed");
                    }
                }
                scan_cursor = batch.records.back();
                scan_more = batch.may_have_more;
            }

            reset_solved_buffers(memory);
            std::uint32_t bucket_local_stop_reason = 0U;
            if (depth_control && depth_control.supports_solve_bucket()) {
                bucket_local_stop_reason = depth_control.solve_bucket_stop_reason(
                    solve_bucket_max_solutions,
                    synchronized_accepted_count,
                    completed_depths,
                    depth,
                    solve_bucket_stop_depth,
                    solve_bucket_first_found_depth_index,
                    solve_bucket_extra_depths,
                    solve_bucket_found_any);
            } else {
                const bool bucket_capacity_reached = solve_bucket_max_solutions != 0ULL &&
                    synchronized_accepted_count >= solve_bucket_max_solutions;
                const bool bucket_depth_reached = solve_bucket_stop_depth != 0U &&
                    completed_depths >= solve_bucket_stop_depth;
                const bool bucket_legacy_window_reached =
                    solve_bucket_stop_depth == 0U &&
                    solve_bucket_found_any &&
                    depth >= solve_bucket_first_found_depth_index + solve_bucket_extra_depths;
                bucket_local_stop_reason =
                    bucket_capacity_reached ? 2U :
                    ((bucket_depth_reached || bucket_legacy_window_reached) ? 1U : 0U);
            }
            const std::uint32_t bucket_global_stop_reason = propagate_host_stop_value(
                bucket_local_stop_reason,
                memory,
                streams,
                nccl_runtime.comm,
                world_size);
            if (bucket_global_stop_reason != 0U) {
                solution_found = solve_bucket_found_any;
                const auto depth_end = std::chrono::steady_clock::now();
                const double depth_sec =
                    std::chrono::duration<double>(depth_end - depth_start).count();
                if (rank == 0U) {
                    if (bucket_global_stop_reason == 2U) {
                        std::cout << "collection_status=capacity_reached\n";
                    } else if (solve_bucket_stop_depth != 0U) {
                        std::cout << "collection_status=depth_reached\n";
                    }
                    std::cout << "solve_bucket_stop=1"
                              << " puzzle_id=" << repair_task.puzzle_id
                              << " depth_index=" << depth
                              << " first_found_depth_index="
                              << solve_bucket_first_found_depth_index
                              << " extra_depths=" << solve_bucket_extra_depths
                              << " records=" << synchronized_accepted_count
                              << " depth_sec=" << depth_sec << "\n";
                }
                break;
            }
        }
        if (solve_bucket_mode) {
            // In bucket mode the dispatcher intentionally does not set stop_flag on hits.
            // Keep building the next frontier until the bucket stop policy above fires.
        } else
        if (world_size > 1U && global_stop_value != 0U) {
            history.finish_all();
            const DistributedReconstructionResult distributed_solution =
                reconstruct_solution_distributed(
                    history,
                    selected_solved_snapshot,
                    solved_neighborhood,
                    stream2_suffix,
                    plan,
                    memory,
                    streams,
                    nccl_runtime.comm,
                    world_size,
                    rank);
            if (!distributed_solution.has_solution) {
                throw std::runtime_error("global stop set but no solved rank reported metadata");
            }
            if (distributed_solution.controller_rank) {
                const State128 final_state =
                    apply_solution_moves(host_initial, distributed_solution.solution.moves, host_generators);
                const bool valid = states_equal_storage(final_state, host_target);
                const double solved_elapsed_sec =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                SolvedSnapshot global_solved = selected_solved_snapshot;
                global_solved.found = true;
                global_solved.count = std::max<std::uint64_t>(global_solved.count, 1U);
                if (global_solved.meta.empty()) {
                    global_solved.meta.push_back(distributed_solution.solved_meta);
                }
                if (global_solved.depth.empty()) {
                    global_solved.depth.push_back(distributed_solution.solved_depth);
                }
                if (global_solved.suffix.empty()) {
                    global_solved.suffix.push_back(distributed_solution.solved_suffix_id);
                }
                write_solution_artifacts(
                    puzzle_id,
                    depth_limit,
                    beam,
                    distributed_solution.solution,
                    host_move_names,
                    final_state,
                    valid,
                    history,
                    global_solved);
                if (!valid) {
                    throw std::runtime_error("CPU solution validation failed: generated state is not target_state");
                }
                task_solution_path = moves_to_path_text(distributed_solution.solution.moves, host_move_names);
                task_solution_length = static_cast<std::int64_t>(distributed_solution.solution.moves.size());
                std::cout << "puzzle_solved=1"
                          << " puzzle_id=" << puzzle_id
                          << " seconds=" << solved_elapsed_sec
                          << " solution_length=" << task_solution_length
                          << " found_depth=" << distributed_solution.solved_depth
                          << " touch_depth="
                          << (distributed_solution.solution.moves.size() - distributed_solution.solved_depth)
                          << " solution=" << task_solution_path
                          << "\n";
            }
            solution_found = true;
            const auto depth_end = std::chrono::steady_clock::now();
            const double depth_sec = std::chrono::duration<double>(depth_end - depth_start).count();
#if BEAM_ENABLE_DEPTH_LOGS
            if (emit_depth_log) {
            std::cout << "depth_global_solved=" << depth
                      << " depth_sec=" << depth_sec
                      << " controller_rank=" << distributed_solution.controller
                      << " local_rank=" << rank
                      << " solved_depth=" << distributed_solution.solved_depth
                      << " stop_requested=" << global_stop_value << "\n";
            }
#endif
            break;
        }
        if (!solve_bucket_mode && selected_solved_snapshot.found) {
            if (selected_solved_snapshot.meta.empty() || selected_solved_snapshot.depth.empty()) {
                throw std::runtime_error("solved flag set but solved metadata list is empty");
            }
            const CandidateMeta solved_meta = selected_solved_snapshot.meta.front();
            const std::uint32_t solved_depth = selected_solved_snapshot.depth.front();
            const std::uint32_t solved_suffix_id =
                selected_solved_snapshot.suffix.empty() ? 0U : selected_solved_snapshot.suffix.front();
            history.finish_all();
            ReconstructedSolution solution =
                reconstruct_solution_from_history(history, solved_meta, solved_depth);
            append_solution_suffixes(
                solution,
                stream2_suffix,
                solved_suffix_id,
                solved_neighborhood,
                solved_meta.hash);
            const State128 final_state = apply_solution_moves(host_initial, solution.moves, host_generators);
            const bool valid = states_equal_storage(final_state, host_target);
            const double solved_elapsed_sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            write_solution_artifacts(
                puzzle_id,
                depth_limit,
                beam,
                solution,
                host_move_names,
                final_state,
                valid,
                history,
                selected_solved_snapshot);
            if (!valid) {
                throw std::runtime_error("CPU solution validation failed: generated state is not target_state");
            }
            task_solution_path = moves_to_path_text(solution.moves, host_move_names);
            task_solution_length = static_cast<std::int64_t>(solution.moves.size());
            std::cout << "puzzle_solved=1"
                      << " puzzle_id=" << puzzle_id
                      << " seconds=" << solved_elapsed_sec
                      << " solution_length=" << task_solution_length
                      << " found_depth=" << solved_depth
                      << " touch_depth=" << (solution.moves.size() - solved_depth)
                      << " solution=" << task_solution_path
                      << "\n";
            solution_found = true;
            const auto depth_end = std::chrono::steady_clock::now();
            const double depth_sec = std::chrono::duration<double>(depth_end - depth_start).count();
#if BEAM_ENABLE_DEPTH_LOGS
            if (emit_depth_log) {
            std::cout << "depth_solved=" << depth
                      << " depth_sec=" << depth_sec
                      << " solved_depth=" << solved_depth
                      << " solved_count=" << selected_solved_snapshot.count
                      << " solved_overflow=" << selected_solved_snapshot.overflow
                      << " stop_requested=" << (state.stop_requested ? 1 : 0) << "\n";
            }
#endif
            break;
        }
        if (!solve_bucket_mode && global_stop_value != 0U) {
            history.finish_all();
#if BEAM_ENABLE_DEPTH_LOGS
            if (emit_depth_log) {
            std::cout << "depth_global_stop_without_local_solution=" << depth
                      << " rank=" << rank
                      << " stop_requested=" << global_stop_value << "\n";
            }
#endif
            solution_found = true;
            break;
        }

        CpuCandidateHistory::Slot& history_slot = history.acquire_slot();
        const bool packed_history = history.gpu_layout.is_compact();
        auto* wide_history = packed_history ? nullptr : static_cast<CandidateMeta*>(history_slot.host);
        const FinalHistoryCopyOptions history_options{
            packed_history ? history_slot.host : nullptr, history_slot.copy_start, history.gpu_layout,
            direct_history};
        const auto final_start = profile_history ? std::chrono::steady_clock::now() :
                                                   std::chrono::steady_clock::time_point{};
        const FinalizeDepthState final_state = finalize_depth_single_gpu(
            plan,
            memory,
            tables,
            streams,
            frontier_size,
            wide_history,
            history_slot.capacity,
            history.copy_stream,
            history_slot.copy_done,
#if BEAM_DEBUG_PATH_TRACE
            tracked_solution.hash_for_depth(depth),
            collective_ptr,
            state.final_clean_counts.empty() ? nullptr : &state.final_clean_counts,
            history_options);
#else
            nullptr,
            collective_ptr,
            state.final_clean_counts.empty() ? nullptr : &state.final_clean_counts,
            history_options);
#endif
        if (profile_history) {
            const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - final_start);
            std::cout << "history_finalize depth=" << depth << " ms=" << elapsed.count() << '\n';
        }
#if BEAM_DEBUG_PATH_TRACE
        if (tracked_solution.enabled) {
            BEAM_CUDA_CHECK(cudaEventSynchronize(history_slot.copy_done));
            tracked_solution.log_prefinal(
                puzzle_id,
                depth,
                final_state,
                host_move_names);
            tracked_solution.scan_depth(
                puzzle_id,
                depth,
                wide_history,
                final_state.final_candidate_count,
                final_state.final_threshold,
                host_move_names,
                world_size <= 1U);
            tracked_solution.sync_depth_across_ranks(
                puzzle_id,
                depth,
                plan,
                memory,
                streams,
                nccl_runtime.comm,
                world_size,
                rank);
        }
#endif
        if (predict_stats.verbose != 0U) {
            BEAM_CUDA_CHECK(cudaEventSynchronize(history_slot.copy_done));
            log_predict_stats(
                predict_stats,
                depth,
                predict_score_hist,
                wide_history,
                final_state,
                state.frontier_size * static_cast<std::uint64_t>(MOVE_COUNT));
        }
        history.commit_slot(history_slot, depth, final_state.final_candidate_count);
        history.pump_completed(false);
        frontier_size = final_state.next_frontier_size;
        last_final_frontier_size = frontier_size;
        last_final_threshold = final_state.final_threshold;
#if BEAM_DEBUG_DEPTH_FLOW_TRACE
        // Opt-in, bounded diagnostic snapshots. Compiled out of release runs;
        // the offline checker compares logical states across all ranks.
        const auto frontier_dump_dir = env_path("BEAM_DEBUG_FRONTIER_DUMP_DIR", "");
        if (!frontier_dump_dir.empty()) {
            if (frontier_size > 1048576ULL || !std::filesystem::is_directory(frontier_dump_dir)) {
                throw std::runtime_error("invalid bounded frontier snapshot request");
            }
            const auto dump_path = frontier_dump_dir /
                ("depth_" + std::to_string(depth) + "_rank_" + std::to_string(rank) + ".bin");
            if (std::filesystem::exists(dump_path)) {
                throw std::runtime_error("frontier snapshot already exists");
            }
            std::vector<State128> snapshot(static_cast<std::size_t>(frontier_size));
            if (!snapshot.empty() && memory.frontier_logical_to_physical != nullptr) {
                const auto chunk_states = std::min<std::size_t>(
                    1024U, plan.post_depth_scratch_bytes / sizeof(State128));
                auto* chunk = reinterpret_cast<State128*>(memory.final.post_depth_scratch);
                if (chunk == nullptr || chunk_states == 0U) {
                    throw std::runtime_error("frontier snapshot scratch buffer is unavailable");
                }
                for (std::size_t begin = 0; begin < snapshot.size(); begin += chunk_states) {
                    const auto count = static_cast<std::uint32_t>(
                        std::min(chunk_states, snapshot.size() - begin));
                    gather_frontier_states_cuda(
                        memory.current_frontier_states, memory.frontier_logical_to_physical,
                        begin, count, chunk, nullptr);
                    BEAM_CUDA_CHECK(cudaMemcpy(snapshot.data() + begin, chunk,
                        count * sizeof(State128), cudaMemcpyDeviceToHost));
                }
            } else if (!snapshot.empty()) {
                BEAM_CUDA_CHECK(cudaMemcpy(snapshot.data(), memory.current_frontier_states,
                    snapshot.size() * sizeof(State128), cudaMemcpyDeviceToHost));
            }
            std::ofstream dump(dump_path, std::ios::binary);
            dump.write(reinterpret_cast<const char*>(snapshot.data()),
                       static_cast<std::streamsize>(snapshot.size() * sizeof(State128)));
            dump.close();
            if (!dump) throw std::runtime_error("frontier snapshot write failed");
        }
        std::cout << "depth_flow_trace"
                  << " rank=" << rank
                  << " depth=" << depth
                  << " phase=summary"
                  << " frontier_size=" << state.frontier_size
                  << " generated=" << state.generated_candidates_total
                  << " threshold_start=" << state.threshold_start
                  << " threshold_start_initialized=" << state.threshold_start_initialized
                  << " threshold_end=" << state.threshold_end
                  << " threshold_end_initialized=" << state.threshold_end_initialized
                  << " stream3_threshold_pass=" << state.stream3_threshold_pass_total
                  << " stream3_unique=" << state.stream3_unique_total
                  << " stream3_local_pending=" << state.stream3_local_pending_total
                  << " stream3_remote_send=" << state.stream3_remote_send_total
                  << " stream5_recv=" << state.stream5_recv_total
                  << " stream3_local_write=" << state.stream3_local_write_total
                  << " stream3_local_spill=" << state.stream3_local_spill_total
                  << " stream3_remote_write=" << state.stream3_remote_write_total
                  << " stream3_remote_spill=" << state.stream3_remote_spill_total
                  << " stream4_clean_after_drain=" << state.stream4_clean_after_drain_total
                  << " stream4_dirty_after_drain=" << state.stream4_dirty_after_drain_total
                  << " final_local_clean=" << final_state.local_clean_before_final
                  << " final_global_less=" << final_state.final_global_less
                  << " final_global_equal=" << final_state.final_global_equal
                  << " final_total_available=" << final_state.final_total_available
                  << " final_global_keep=" << final_state.final_global_keep_count
                  << " final_threshold=" << final_state.final_threshold
                  << " final_candidate_count=" << final_state.final_candidate_count
                  << " final_request_count=" << final_state.final_request_count
                  << " next_frontier_size=" << final_state.next_frontier_size
                  << "\n";
#endif
        const auto depth_end = std::chrono::steady_clock::now();
        const double depth_sec = std::chrono::duration<double>(depth_end - depth_start).count();
        if (!benchmark_frontier.empty()) {
            std::cout << "calibration_depth=" << depth
                      << " rank=" << rank
                      << " parents=" << benchmark_parent_count
                      << " depth_sec=" << depth_sec
                      << " next_frontier_size=" << frontier_size << std::endl;
        }
        bool exclude_trial = false;
        if(benchmark_grow_steps) {
            // The global keep count is shared by every rank. Local fullness
            // alone must never decide when ranks stop collective execution.
            calibration_global_full = final_state.final_global_keep_count == plan.derived.global_beam_width_effective;
            if(calibration_input_full) {
                if(calibration_input_parents != benchmark_parent_count)
                    throw std::runtime_error("natural calibration rank frontier mismatch");
                const auto token = beam::calibration::depth_token(depth_sec);
                exclude_trial = beam::calibration::excludes_gain(beat_seconds, calibration_saturated_steps, token);
                std::cout << "calibration_depth=" << calibration_saturated_steps++
                          << " rank=" << rank << " parents=" << calibration_input_parents
                          << " depth_sec=" << token << " search_depth=" << depth
                          << " next_frontier_size=" << frontier_size << std::endl;
            }
        }
        if (runtime_depth_timing) {
            std::cout << "owner_exchange_bytes depth=" << depth << " rank=" << rank
                      << " sent=" << state.candidate_send_items
                      << " received=" << state.candidate_recv_items
                      << " candidate_tx=" << state.candidate_send_items * owner_record_bytes
                      << " counts_tx=" << state.candidate_count_bytes
                      << " final_payload_tx=" << final_state.final_peer_payload_bytes
                      << " final_counts_tx=" << final_state.final_peer_count_bytes << '\n';
            if (final_state.ordinal_tail_rounds || final_state.ordinal_credit_rounds)
                std::cout << "ordinal_reuse depth=" << depth << " rank=" << rank
                          << " prepass=" << static_cast<unsigned>(final_state.ordinal_prepass)
                          << " credits=" << final_state.ordinal_credit_rounds
                          << " tail=" << final_state.ordinal_tail_rounds
                          << " staged=" << final_state.ordinal_staged << '\n';
        }
        if(runtime_depth_timing) std::cout << "runtime_depth_done=" << depth
            << " depth_sec=" << depth_sec << std::endl;
#if BEAM_ENABLE_DEPTH_LOGS
        if (emit_depth_log) {
#if BEAM_DEBUG_STREAM_TIMING
        const double stream4_avg_ms =
            state.stream4_jobs_launched == 0U ? 0.0 :
            state.stream4_ms_total / static_cast<double>(state.stream4_jobs_launched);
        const double stream3_batch_ms =
            state.stream3_jobs_launched == 0U ? 0.0 :
            state.stream3_ring_ms_total / static_cast<double>(state.stream3_jobs_launched);
        const double stream3_candidates_per_sec =
            state.stream3_ring_ms_total <= 0.0 ? 0.0 :
            (static_cast<double>(state.stream3_jobs_launched) *
             static_cast<double>(config.stream3_batch_candidates) * 1000.0) /
            state.stream3_ring_ms_total;
        const double stream4_candidates_per_sec =
            state.stream4_ms_total <= 0.0 ? 0.0 :
            (static_cast<double>(state.stream4_jobs_launched) *
             static_cast<double>(config.stream4_batch_candidates) * 1000.0) /
            state.stream4_ms_total;
        const std::uint64_t spill_peak_ratio_ppm =
            config.global_spill_capacity == 0U ? 0ULL :
            (static_cast<std::uint64_t>(state.global_spill_peak) * 1'000'000ULL) /
                static_cast<std::uint64_t>(config.global_spill_capacity);
        const double stream5_ms_total = state.stream5_ms_total + final_state.stream5_threshold_ms;
#endif
        std::cout << "depth_done=" << depth
                  << " depth_sec=" << depth_sec
                  << " ring_slot_jobs=" << state.ring_slot_jobs_launched
                  << " stream3_jobs=" << state.stream3_jobs_launched
                  << " stream4_jobs=" << state.stream4_jobs_launched
                  << " stream4_slots_used=" << state.stream4_active_sort_slots_used
#if BEAM_DEBUG_STREAM_TIMING
                  << " stream12_ms=" << state.stream12_ms_total
                  << " stream12_max_ms=" << state.stream12_ms_max
                  << " stream3_ring_ms=" << state.stream3_ring_ms_total
                  << " stream3_ring_max_ms=" << state.stream3_ring_ms_max
                  << " stream3_spill_drain_ms=" << state.stream3_spill_drain_ms_total
                  << " stream3_final_filter_ms=" << final_state.stream3_final_filter_ms
                  << " stream3_final_materialize_ms=" << final_state.stream3_final_materialize_ms
                  << " stream3_reset_ms=" << final_state.stream3_reset_ms
                  << " stream4_ms=" << state.stream4_ms_total
                  << " stream4_max_ms=" << state.stream4_ms_max
                  << " stream4_avg_ms=" << stream4_avg_ms
                  << " stream5_ms=" << stream5_ms_total
                  << " stream4_pending_max=" << state.stream4_pending_shards_max
                  << " stream4_busy_max=" << state.stream4_busy_slots_max
                  << " global_spill_peak=" << state.global_spill_peak
#endif
                  << " threshold_updates_depth=" << state.threshold_updates
                  << " final_threshold=" << final_state.final_threshold
                  << " final_candidate_count=" << final_state.final_candidate_count
                  << " final_request_count=" << final_state.final_request_count
                  << " next_frontier_size=" << frontier_size
                  << " history_bytes_received=" << history.bytes_received
                  << " history_bytes_stored=" << history.bytes_stored
                  << " history_bytes_stored_ram=" << history.bytes_stored_ram
                  << " history_bytes_stored_disk=" << history.bytes_stored_disk
                  << " history_bytes_pruned=" << history.bytes_pruned << "\n";
#if BEAM_DEBUG_STREAM_TIMING
        std::cout << "throughput_probe"
                  << " depth=" << depth
                  << " stream3_batch_ms=" << stream3_batch_ms
                  << " stream3_candidates_per_sec=" << stream3_candidates_per_sec
                  << " stream4_batch_ms=" << stream4_avg_ms
                  << " stream4_candidates_per_sec=" << stream4_candidates_per_sec
                  << " spill_peak=" << state.global_spill_peak
                  << " spill_capacity=" << config.global_spill_capacity
                  << " spill_peak_ratio_ppm=" << spill_peak_ratio_ppm << "\n";
#endif
        }
#endif
        const bool calibration_limit_reached =
            benchmark_grow_steps && calibration_saturated_steps == benchmark_grow_steps;
        if (depth_control) {
            if (!depth_control.continue_after(
                    BEAM_DEPTH_BEFORE_FRONTIER_COLLECTIVE,
                    calibration_limit_reached,
                    false,
                    0U)) {
                break;
            }
        } else if (calibration_limit_reached) {
            break;
        }
        const auto frontier_vote = propagate_frontier_live(
            frontier_size, memory, streams, nccl_runtime.comm, world_size, exclude_trial);
        const bool range_excluded = frontier_vote == beam::calibration::range_excluded;
        const bool frontier_live = frontier_vote != 0U && !range_excluded;
        std::uint32_t tracked_path_stop = 0U;
#if BEAM_DEBUG_PATH_TRACE
        if (tracked_solution.should_stop_after_missing(depth)) {
            tracked_path_stop = 1U;
        } else if (tracked_solution.enabled &&
                   tracked_solution.stop_after_path &&
                   depth + 1U >= tracked_solution.moves.size()) {
            tracked_path_stop = 2U;
        }
#endif
        bool continue_depths = true;
        if (depth_control) {
            continue_depths = depth_control.continue_after(
                BEAM_DEPTH_AFTER_FRONTIER_COLLECTIVE,
                false,
                frontier_live,
                tracked_path_stop);
        } else {
            continue_depths = frontier_live && tracked_path_stop == 0U;
        }
        if (range_excluded) {
            std::cout << "calibration_range_excluded=1" << std::endl;
            break;
        }
        if (!continue_depths) {
#if BEAM_DEBUG_PATH_TRACE
            if (frontier_live && tracked_path_stop == 1U) {
                std::cout << "track_solution_stop=1"
                          << " puzzle_id=" << puzzle_id
                          << " depth=" << depth
                          << " reason=tracked_path_missing_extra_depths_elapsed"
                          << " first_missing_depth=" << tracked_solution.first_missing_depth
                          << " extra_depths=" << tracked_solution.missing_stop_extra_depths
                          << "\n";
            } else if (frontier_live && tracked_path_stop == 2U) {
                std::cout << "track_solution_stop=1"
                          << " puzzle_id=" << puzzle_id
                          << " depth=" << depth
                          << " reason=tracked_path_exhausted_without_solution\n";
            }
#endif
            break;
        }
    }
    const auto end = std::chrono::steady_clock::now();
    const double elapsed_sec = std::chrono::duration<double>(end - start).count();
    const auto history_flush_start = std::chrono::steady_clock::now();
    // The Python verifier also consumes these fields from release builds.
    if (BEAM_ENABLE_DEBUG_LOGS || benchmark_grow_steps || !benchmark_frontier.empty())
        std::cout << "completed_depths=" << completed_depths
                  << "\nlast_final_frontier_size=" << last_final_frontier_size << std::endl;
    if(benchmark_grow_steps)
        std::cout << "calibration_saturated_steps=" << calibration_saturated_steps << std::endl;
    history.finish_all();
    const auto history_flush_end = std::chrono::steady_clock::now();
    const double history_flush_sec = std::chrono::duration<double>(history_flush_end - history_flush_start).count();
    const double avg_depth_sec = completed_depths == 0 ? 0.0 : elapsed_sec / static_cast<double>(completed_depths);
#if BEAM_ENABLE_DEBUG_LOGS
    std::cout << "elapsed_sec=" << elapsed_sec << "\n";
    std::cout << "avg_depth_sec=" << avg_depth_sec << "\n";

    std::cout << "last_final_threshold=" << last_final_threshold << "\n";
    std::cout << "threshold_updates=" << total_threshold_updates << "\n";
    std::cout << "solution_found=" << (solution_found ? 1 : 0) << "\n";
    std::cout << "history_mode=" << history_mode_name(history.mode) << "\n";
    std::cout << "history_depth_count=" << history.depth_counts.size() << "\n";
    std::cout << "history_bytes_received=" << history.bytes_received << "\n";
    std::cout << "history_bytes_stored=" << history.bytes_stored << "\n";
    std::cout << "history_bytes_stored_ram=" << history.bytes_stored_ram << "\n";
    std::cout << "history_bytes_stored_disk=" << history.bytes_stored_disk << "\n";
    std::cout << "history_bytes_pruned=" << history.bytes_pruned << "\n";
    std::cout << "history_flush_sec=" << history_flush_sec << "\n";
#endif
    if (grow_copy_only) {
        history.destroy();
        std::cout << "calibration_goal_hit=" << static_cast<unsigned>(calibration_goal_hit)
                  << "\ncalibration_completed_depths=" << completed_depths
                  << "\ncalibration_copy_bytes_overflow=" << static_cast<unsigned>(history.copy_bytes_overflow)
                  << std::endl;
        return 0;
    }
    if (solve_bucket_mode) solution_found = solve_bucket_found_any;
    if (solve_bucket_mode && rank == 0U) {
        std::cout << "solve_bucket_summary=1"
                  << " puzzle_id=" << repair_task.puzzle_id
                  << " records=" << solve_bucket_record_count
                  << " best_length=" << task_solution_length
                  << " known_length=" << solve_bucket_known_length
                  << " result_tsv=" << solve_bucket_result_path.string()
                  << "\n";
        for (const auto& [length, count] : solve_bucket_counts_by_length) {
            std::cout << "solve_bucket_length_count"
                      << " puzzle_id=" << repair_task.puzzle_id
                      << " length=" << length
                      << " count=" << count << "\n";
        }
        if (task_solution_length >= 0) {
            std::cout << "puzzle_solved=1"
                      << " puzzle_id=" << repair_task.puzzle_id
                      << " seconds=" << elapsed_sec
                      << " solution_length=" << task_solution_length
                      << " solution=" << task_solution_path
                      << "\n";
        }
    }
    if (!solution_found) {
        // Reserve an exclusive directory: rank and repeated launches must not
        // truncate one another, even when they finish in the same clock tick.
        const auto tick = std::chrono::system_clock::now().time_since_epoch().count();
        std::filesystem::path diagnostic_dir;
        std::filesystem::create_directories("test_results");
        for (unsigned attempt = 0; attempt < 1024; ++attempt) {
            const auto candidate = std::filesystem::path("test_results") /
                ("unsolved_run_" + std::to_string(tick) + "_r" +
                 std::to_string(rank) + "_" + std::to_string(attempt));
            if (std::filesystem::create_directory(candidate)) {
                diagnostic_dir = candidate;
                break;
            }
        }
        if (diagnostic_dir.empty()) throw std::runtime_error("cannot reserve unsolved diagnostic directory");
        const std::filesystem::path no_solution_log =
            diagnostic_dir /
            ("no_solution_p" + std::to_string(puzzle_id) +
             "_d" + std::to_string(depth_limit) +
             "_b" + std::to_string(beam) + ".log");
        std::ofstream no_solution(no_solution_log);
        if (!no_solution) throw std::runtime_error("cannot open unsolved diagnostic log");
        no_solution << "rank=" << rank << "\n";
        no_solution << "world_size=" << world_size << "\n";
        no_solution << "solution_found=0\n";
        no_solution << "completed_depths=" << completed_depths << "\n";
        no_solution << "history_mode=" << history_mode_name(history.mode) << "\n";
        no_solution << "history_dir=" << history.dir.string() << "\n";
        no_solution << "history_depth_count=" << history.depth_counts.size() << "\n";
        no_solution << "history_bytes_received=" << history.bytes_received << "\n";
        no_solution << "history_bytes_stored=" << history.bytes_stored << "\n";
        no_solution << "history_bytes_stored_ram=" << history.bytes_stored_ram << "\n";
        no_solution << "history_bytes_stored_disk=" << history.bytes_stored_disk << "\n";
        no_solution << "history_bytes_pruned=" << history.bytes_pruned << "\n";
        no_solution.flush();
        if (!no_solution) throw std::runtime_error("cannot write unsolved diagnostic log");
        std::cout << "puzzle_solved=0"
                  << " puzzle_id=" << puzzle_id
                  << " seconds=" << elapsed_sec
                  << " solution_length=-1"
                  << " solution="
                  << "\n";
#if BEAM_ENABLE_DEBUG_LOGS
        std::cout << "no_solution_log=" << no_solution_log.string() << "\n";
#endif
    }

    terminal_solution_found = solution_found;
    terminal_completed_depths = completed_depths;
    history.destroy();
    if (repair_resident_mode && rank == 0U) {
        const std::int64_t old_len = static_cast<std::int64_t>(repair_task.old_segment_len);
        repair_result
            << repair_task.solution_job_id << '\t'
            << repair_task.repair_id << '\t'
            << repair_task.puzzle_id << '\t'
            << repair_task.start_step << '\t'
            << repair_task.target_step << '\t'
            << repair_task.old_segment_len << '\t'
            << (solution_found ? 1 : 0) << '\t'
            << (solution_found ? task_solution_length : old_len) << '\t'
            << ((solution_found ? task_solution_length : old_len) - old_len) << '\t'
            << (solution_found ? task_solution_path : repair_task.old_segment_path) << '\t'
            << repair_task.prefix_path << '\t'
            << repair_task.suffix_path << '\n';
        repair_result.flush();
    }
    if(resident.enabled()) {
        BEAM_CUDA_CHECK(cudaDeviceSynchronize());
        resident.complete(task_index);
    }
    }
    if (publish_rank_status) {
        beam::rank_status::publish(required_env_path("BEAM_RANK_STATUS_DIR"),
            rank, cli_puzzle_id, terminal_solution_found, terminal_completed_depths);
    }
    return 0;
    };

    using Startup = native_capacity::Startup<RuntimeConfigBuild>;
    std::uint64_t setup_attempts = 0;
    // Upload is local and disposable. Only after every rank left run_plan
    // may a failed device allocation trigger a joint retry with the same K.
    const auto admit = [&](std::uint64_t k, std::uint32_t rows, std::uint64_t charge, bool physical) {
        Startup current{cohort_build(k, rows, charge)};
        for (;;) {
            const auto& build = current.build;
            bool host_refused = false, device_refused = false;
            std::exception_ptr failure, history, device;
            const bool upload = physical && (!automatic_width || native_capacity::parallel(build));
            if (upload) ++setup_attempts;
            try {
                (void)host_admission(build.plan);
                if (upload) {
                    std::ostringstream startup_log;
                    auto* previous = std::cout.rdbuf(startup_log.rdbuf());
                    beam::native::ScopeExit restore([&] { std::cout.rdbuf(previous); });
#if BEAM_HAS_LIBTORCH_STREAM1
                    if (cold_torch) stream1_libtorch::RingSlotLauncher::begin_observation(device_local_rank);
#endif
                    run_plan(k, build, &current.local_setup);
                }
            } catch (const host_memory::HistoryCapacityError&) {
                host_refused = true;
                history = std::current_exception();
            } catch (const DeviceCapacityError&) {
                device_refused = true;
                device = std::current_exception();
                const auto pending = cudaGetLastError();
                if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation)
                    failure = std::make_exception_ptr(std::runtime_error(cudaGetErrorString(pending)));
            } catch (...) {
                failure = std::current_exception();
            }
#if BEAM_HAS_LIBTORCH_STREAM1
            if (upload && cold_torch) {
                try {
                    stream1_libtorch::RingSlotLauncher::release_observation();
                } catch (...) {
                    if (!failure) failure = std::current_exception();
                }
            }
#endif
            current.peak = current.local_setup;
            current.required = build.estimated_required_device_bytes;
            if (cluster_search) {
                const auto verdict = native_capacity::fields(host_refused, device_refused,
                    static_cast<bool>(failure), current.local_setup, current.required, free_before);
                const auto ranks = votes.gather(verdict);
                for (const auto& row : ranks) {
                    host_refused |= row[0] != 0;
                    device_refused |= row[1] != 0;
                    if (row[2] && !failure)
                        failure = std::make_exception_ptr(std::runtime_error("peer failed native admission"));
                }
                if (selecting && upload && !host_refused && !device_refused && !failure)
                    current.price(ranks, planning_free, rank);
            }
            if (failure) std::rethrow_exception(failure);
            if (host_refused) {
                if (history) std::rethrow_exception(history);
                throw host_memory::HistoryCapacityError("peer refused native history capacity");
            }
            if (!device_refused) return current;
            if (!upload || manual_layout || env_present("BEAM_SINGLE_FRONTIER") || build.config.single_frontier) {
                if (!device) throw RejectedSetup("peer CUDA setup allocation");
                try {
                    std::rethrow_exception(device);
                } catch (const DeviceCapacityError& error) {
                    throw RejectedSetup(error.what());
                }
            }
            current = Startup{cohort_build(k, rows, charge, &build)};
            current.recovered = true;
        }
    };

    if(env_bool("BEAM_CALIBRATION_PLAN_SESSION",false)) {
        // One context/NCCL owner and one model manifest for all capacity queries.
        // Only a requested setup observation allocates graphs. No depth is run.
        const std::vector<std::string> allowed={"BEAM_B_MICRO","BEAM_STREAM3_RING_SLOTS","BEAM_RING_COUNT",
            "BEAM_SHARD_COUNT","BEAM_STREAM4_BATCH_CANDIDATES","BEAM_STREAM4_ACTIVE_SORT_SLOTS",
            "BEAM_GPU_HEADROOM_BYTES","BEAM_STREAM5_SHARED_SLOT","BEAM_SINGLE_FRONTIER"};
        std::map<std::string,std::string> original;
        for(const auto& key:allowed) if(const char* value=std::getenv(key.c_str())) original[key]=value;
        std::optional<StaticDeviceMemory> component_memory;
        std::optional<StaticMemoryPlan> component_plan;
        std::cout<<nlohmann::json({{"ready",true},{"rank",rank},{"free_bytes_snapshot",free_before},
            {"component_protocol","persistent-exact-capacity-v1"},
            {"component_sample_protocol","observed-range-v1"},
            {"ring_depth_tuning",1},{"shared_slot_binding",1},{"single_frontier_binding",1},
            {"startup_protocol","cuda-setup-v1"}}).dump()<<std::endl;
        std::string line;
        while(std::getline(std::cin,line)) {
            const auto request=nlohmann::json::parse(line);
            if(request.value("stop",false)) break;
            if(request.value("cancel_component",false)) {
                if(component_memory) free_static_device_memory(*component_memory);
                component_memory.reset();component_plan.reset();
                std::cout<<nlohmann::json({{"cancelled",true},{"rank",rank}}).dump()<<std::endl;continue;
            }
            if(request.value("run_component",false)) {
                if(!component_memory || !component_plan) throw std::runtime_error("component session has no prepared allocation");
                nlohmann::json result;
                try {result=beam::component_probe::run(*component_plan,*component_memory,nccl_runtime.comm);}
                catch(...) {free_static_device_memory(*component_memory);component_memory.reset();component_plan.reset();throw;}
                free_static_device_memory(*component_memory);component_memory.reset();component_plan.reset();
                std::cout<<result.dump()<<std::endl;continue;
            }
            for(const auto& key:allowed) {
                const auto found=original.find(key);
                if(found==original.end()) unsetenv(key.c_str());
                else setenv(key.c_str(),found->second.c_str(),1);
            }
            const auto overrides=request.value("environment",nlohmann::json::object());
            for(auto item=overrides.begin();item!=overrides.end();++item) {
                if(std::find(allowed.begin(),allowed.end(),item.key())==allowed.end())
                    throw std::runtime_error("plan session cannot change semantic/capacity policy");
                const auto value=item.value().get<std::string>();
                parse_u64(value.c_str(),item.key().c_str());
                if((item.key()=="BEAM_STREAM5_SHARED_SLOT" || item.key()=="BEAM_SINGLE_FRONTIER") &&
                   ((value!="0" && value!="1") ||
                    (original.count(item.key()) && original.at(item.key())!=value)))
                    throw std::runtime_error("plan session cannot change an explicit layout pin: "+item.key());
                setenv(item.key().c_str(),value.c_str(),1);
            }
            const auto requested=request.at("beam").get<std::uint64_t>();
            const bool measure = request.value("measure_startup", false);
            if (cluster_search) {
                // A per-request pin can change the number of votes. Agree
                // before branching even if one rank has no candidate.
                const auto policy = native_capacity::fields(requested, measure,
                    request.value("prepare_component", false),
                    env_present("BEAM_SINGLE_FRONTIER"), env_u32("BEAM_SINGLE_FRONTIER", 0),
                    env_present("BEAM_STREAM5_SHARED_SLOT"), env_u32("BEAM_STREAM5_SHARED_SLOT", 0));
                for (const auto& peer : votes.gather(policy))
                    if (policy != peer) throw std::runtime_error("cluster ranks disagree on planner request");
            }
            try {
                if (measure && (component_memory || request.value("prepare_component", false)))
                    throw std::runtime_error("cannot measure startup with a live component arena");
                const auto chosen = measure ? admit(requested, 0, 0, true) : Startup{cohort_build(requested)};
                const auto& build=chosen.build;
                const auto& c=build.config;const auto& p=build.plan;
                if(request.value("prepare_component",false)) {
                    if(component_memory) throw std::runtime_error("component session allocation is already owned");
                    component_plan=p;component_memory.emplace();
                    allocate_static_device_memory(p,*component_memory);
                    std::cout<<nlohmann::json({{"prepared",true},{"rank",rank}}).dump()<<std::endl;continue;
                }
                const auto host = host_admission(p);
                nlohmann::json receipt = {{"admitted",true},{"plan",{
                    {"history_rank_required_bytes",host.rank_required},
                    {"history_rank_pinned_bytes",host.rank_pinned},
                    {"history_rank_staging_bytes",host.rank_staging},
                    {"history_shared_required_bytes",host.required},
                    {"history_shared_available_bytes",host.available},
                    {"history_shared_headroom_bytes",host.headroom},
                    {"GLOBAL_BEAM_WIDTH_EFFECTIVE",p.derived.global_beam_width_effective},
                    {"BEAM_WIDTH_ALIGNMENT",p.derived.beam_width_alignment},
                    {"WORLD_SIZE",c.world_size},{"LOCAL_RANK",c.local_rank},
                    {"B_MICRO",c.b_micro},{"SHARD_COUNT",c.shard_count},
                    {"STREAM3_OWNER_TILED",static_cast<unsigned>(c.stream3_owner_tiled)},
                    {"STREAM5_SHARED_SLOT",static_cast<unsigned>(c.stream5_shared_slot)},
                    {"STREAM5_COMPACT_WIRE",static_cast<unsigned>(c.stream5_compact_wire)},
                    {"single_frontier", static_cast<unsigned>(p.config.single_frontier)},
                    {"single_frontier_binding",1},
                    {"reuse_retired_survivors", static_cast<unsigned>(c.reuse_retired_survivors)},
                    {"survivor_overlap_bytes", p.survivor_overlap_bytes},
                    {"final_birth_placement", static_cast<unsigned>(collective.final_placement_control != nullptr)},
                    {"STREAM4_BATCH_ALIGNMENT",c.stream4_batch_alignment},
                    {"STREAM3_RING_SLOTS",build.stream3_ring_slots},{"RING_COUNT",c.ring_count},
                    {"ring_depth_tuning",1},
                    {"STREAM1_CONCURRENCY",c.inference_parallelism},
                    {"preferred_sort_slots",build.preferred_sort_slots},
                    {"rank_sort_blocks",rank_sort.blocks_per_wave},
                    {"cohort_sort_blocks",sort_residency.blocks_per_wave},
                    {"concurrent_sort_blocks",sort_residency.concurrent_blocks},
                    {"preferred_ring_count",build.preferred_ring_count},
                    {"preferred_staging_slots",build.preferred_staging_slots},
                    {"resident_staging_slots",build.resident_staging_slots},
                    {"rank_mark_candidates",rank_mark_candidates},{"cohort_mark_candidates",mark_candidates},
                    {"STREAM4_ACTIVE_SORT_SLOTS",c.stream4_active_sort_slots},
                    {"STREAM4_BATCH_CANDIDATES",c.stream4_batch_candidates},
                    {"SHARD_CAPACITY_CANDIDATES",c.shard_capacity_candidates},
                    {"frontier_state_capacity",p.frontier_states},
                    {"estimated_required_device_bytes",build.estimated_required_device_bytes},
                    {"final_history_entry_bytes",p.final_history_entry_bytes},
                    {"final_donor_entry_bytes",c.world_size > 1U ? p.final_selected_entry_bytes : 0U},
                    {"final_donor_capacity",c.world_size > 1U ? p.final_selected_candidate_capacity : 0U},
                    {"selection_bytes",p.layout_phase2_select_bytes},
                    {"materialization_bytes",p.layout_phase3_materialize_bytes},
                    {"union_bytes",p.layout_union_bytes},
                    {"survivor_offset_bytes",p.survivor_offset_bytes},
                    {"GLOBAL_THRESHOLD_UPDATE_PERIOD_SHARDS",c.global_threshold_update_period_shards},
                    {"gpu_headroom_bytes",build.gpu_headroom_bytes},
                    {"gpu_budget_bytes",build.gpu_budget_bytes}}}};
                if (measure) receipt["plan"]["startup_overhead_bytes"] = chosen.local_setup;
                if (chosen.recovered) receipt["single_frontier_recovery"] = true;
                std::cout<<receipt.dump()<<std::endl;
            } catch(const host_memory::HistoryCapacityError& error) {
                std::cout<<nlohmann::json({{"admitted",false},{"capacity_rejected",true},
                    {"reason",error.what()}}).dump()<<std::endl;
            } catch(const RejectedSetup& error) {
                std::cout<<nlohmann::json({{"admitted",false},{"capacity_rejected",true},
                    {"reason",std::string("CUDA setup allocation: ")+error.what()}}).dump()<<std::endl;
            } catch(const std::runtime_error& error) {
                const std::string message=error.what();
                if(message.rfind("no runtime config fits GPU/final-layout budget:",0)!=0) throw;
                std::cout<<nlohmann::json({{"admitted",false},{"capacity_rejected",true},{"reason",message}}).dump()<<std::endl;
            }
        }
        if(component_memory) free_static_device_memory(*component_memory);
        return 0;
    }
    if (selecting) {
        const auto started = std::chrono::steady_clock::now();
        const auto factor = stream1_rows_per_parent(stream1_model);
        const bool flat_epilogue = !use_libtorch_stream1_executor &&
            stream1_model.backend == STREAM1_BACKEND_MLP &&
            stream1_model.normalization != STREAM1_NORM_LAYERNORM;
        auto initial_batch = automatic_batch
            ? native_capacity::cold_batch(cohort_thread_rows, factor, MOVE_COUNT, STATE_STORAGE_LEN,
                                         flat_epilogue ? stream1_model.hidden2 : 0U)
            : stream1_parent_batch_from_row_budget(requested_rows, stream1_model);
        // Each local logical slot requires one state and one record in
        // each survivor bank. Intersect this necessary bound with the
        // collective's most constrained rank and the local index ABI.
        const auto per_rank = std::min<std::uint64_t>(UINT32_MAX,
            planning_free / (sizeof(State128) + 2 * sizeof(CandidateMeta)));
        const auto physical_ceiling = per_rank * world_size;
        if (!physical_ceiling || (!automatic_width && beam > physical_ceiling))
            throw std::runtime_error("no runtime config fits GPU/final-layout budget: frontier and both banks");
        const auto upper = automatic_width ? native_domain::layer_ceiling(
            host_initial.v, STATE_LEN, host_generators, cli_depth_limit,
            physical_ceiling, STATE_STORAGE_LEN) : beam;
        if (automatic_batch) {
            // Depth D only expands parents through D-1. A fixed width is
            // still exact when the graph cannot fill that many positions.
            // The packet never needs more than the hardware scale.
            const auto cap = std::min<std::uint64_t>(upper,
                static_cast<std::uint64_t>(initial_batch) * world_size);
            const auto parents = native_domain::layer_ceiling(host_initial.v, STATE_LEN, host_generators,
                cli_depth_limit ? cli_depth_limit - 1U : 0U, cap, STATE_STORAGE_LEN);
            initial_batch = static_cast<std::uint32_t>(native_capacity::local_quota(parents, world_size));
        }
        std::optional<Startup> confirmed;
        const auto probe = [&](std::uint64_t k, std::uint32_t batch, std::uint64_t charge, bool physical) {
            if (physical && confirmed && confirmed->reprice(k, batch, charge, planning_free))
                return native_capacity::Admission{true, confirmed->peak};
            const auto rows = stream1_inference_rows(batch, stream1_model);
            if (rows > UINT32_MAX) throw std::overflow_error("inference row count overflow");
            try {
                auto result = admit(k, static_cast<std::uint32_t>(rows), charge, physical);
                if (automatic_width && !native_capacity::parallel(result.build))
                    return native_capacity::Admission{false, 0};
                const auto peak = result.peak;
                if (physical) confirmed = std::move(result);
                return native_capacity::Admission{true, peak};
            } catch (const host_memory::HistoryCapacityError& error) {
                std::cout << "history_capacity_rejection=" << error.what() << '\n';
            } catch (const RejectedSetup&) {
                // Only a completed vote can reject this K for a setup OOM.
            } catch (const std::runtime_error& error) {
                if (!native_capacity::capacity_error(error)) throw;
            }
            return native_capacity::Admission{false, 0};
        };
        const auto selected = native_capacity::choose(upper, world_size, initial_batch,
            automatic_width, automatic_batch, upper < physical_ceiling, requested_charge, probe, cold_torch);
        if (!confirmed || !confirmed->reprice(selected.width, selected.batch, selected.headroom, planning_free))
            throw std::logic_error("native selection lost the confirmed executable");
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (cold_torch) {
            std::cout << "native_cold_forwards=" << cold_forwards << "\n"
                      << "native_cold_forward_growth_bytes=" << cold_reserved_growth << "\n";
        }
        std::cout << "native_control_width=" << selected.width << "\n"
                  << "native_control_batch=" << selected.batch << "\n"
                  << "native_control_width_upper=" << upper << "\n"
                  << "native_control_headroom_bytes=" << selected.headroom << "\n"
                  << "native_control_probes=" << selected.tests << "\n"
                  << "native_control_setup_requests=" << setup_attempts << "\n"
                  << "single_frontier_recovery=" << static_cast<unsigned>(confirmed->recovered) << "\n"
                  << "native_control_seconds=" << elapsed << "\n";
        return run_plan(selected.width, confirmed->build, nullptr);
    }
    const RuntimeConfigBuild config_build = cohort_build(beam);
    return run_plan(beam, config_build, nullptr);
}

#if !defined(BEAM_NATIVE_SHARED)
int main(int argc, char** argv) {
    try {
#if defined(__linux__)
        // A bare executable needs the same behavior as the cluster launchers.
        if ((argc == 4 || argc == 6) && std::string(argv[3]) == "max") {
            if (setenv("CUDA_MODULE_LOADING", "EAGER", 1) ||
                setenv("CUDA_MODULE_DATA_LOADING", "EAGER", 1))
                throw std::runtime_error("cannot prepare eager kernel loading");
        }
#endif
        return run_production_runner(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "production_runner_error=" << error.what() << std::endl;
        return 1;
    } catch (...) {
        std::cerr << "production_runner_error=unknown exception" << std::endl;
        return 1;
    }
}
#endif
