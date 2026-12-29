#include "runtime_config.hpp"
#include "../src/stream4_flush.hpp"
#define BEAM_STREAM1_WEIGHT_IO_MANIFEST_ONLY
#include "../tools/stream1_weight_io.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace beam {

namespace {

std::uint64_t checked_product(std::uint64_t a, std::uint64_t b, const char* context) {
    if (b != 0 && a > std::numeric_limits<std::uint64_t>::max() / b)
        throw std::overflow_error(std::string(context) + " exceeds uint64");
    return a * b;
}

std::uint64_t parse_u64(const char* text, const char* name) {
    if (text == nullptr || *text == '\0') {
        throw std::invalid_argument(std::string("invalid numeric argument: ") + name);
    }
    std::uint64_t value = 0;
    for (const char* cursor = text; *cursor != '\0'; ++cursor) {
        if (*cursor < '0' || *cursor > '9') {
            throw std::invalid_argument(std::string("invalid numeric argument: ") + name);
        }
        const auto digit = static_cast<std::uint64_t>(*cursor - '0');
        if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10) {
            throw std::invalid_argument(std::string("numeric argument exceeds uint64: ") + name);
        }
        value = value * 10 + digit;
    }
    return value;
}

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

bool env_equals(const char* name, const char* expected) {
    const char* value = std::getenv(name);
    return value != nullptr && std::strcmp(value, expected) == 0;
}

std::uint32_t required_env_u32(const char* name) {
    if (!env_present(name)) {
        throw std::invalid_argument(std::string("manual runtime config requires env: ") + name);
    }
    return env_u32(name, 0);
}

std::uint32_t checked_u32(std::uint64_t value, const char* name) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string("value exceeds uint32: ") + name);
    }
    return static_cast<std::uint32_t>(value);
}

std::uint32_t round_up_u32(std::uint64_t value, std::uint32_t alignment) {
    return checked_u32(round_up(value, alignment), "round_up_u32");
}

std::uint64_t scaled_round_up(std::uint64_t value, std::uint64_t ppm) {
    constexpr std::uint64_t scale = 1'000'000ULL;
    // Decompose both factors: reject only overflow of the final result,
    // not an intermediate product that would become representable after /scale.
    const auto whole = checked_product(value / scale, ppm, "PPM scale");
    const auto remainder = value % scale;
    const auto tail_whole = checked_product(remainder, ppm / scale, "PPM scale");
    const auto tail_product = remainder * (ppm % scale); // strictly below 10^12
    const auto tail_fraction = tail_product / scale + (tail_product % scale != 0ULL);
    const auto maximum = std::numeric_limits<std::uint64_t>::max();
    if (tail_whole > maximum - whole || tail_fraction > maximum - whole - tail_whole)
        throw std::overflow_error("PPM scale exceeds uint64");
    return whole + tail_whole + tail_fraction;
}

std::uint64_t ceil_log2_u64(std::uint64_t value) {
    if (value <= 1ULL) {
        return 0ULL;
    }
    std::uint64_t bits = 0;
    std::uint64_t current = value - 1ULL;
    while (current != 0ULL) {
        current >>= 1U;
        ++bits;
    }
    return bits;
}

std::uint64_t estimate_stream1_weight_bytes(const Stream1ModelConfig& model) {
    constexpr std::uint64_t fp16 = sizeof(std::uint16_t);
    switch (model.backend) {
    case STREAM1_BACKEND_MLP: {
        std::uint64_t total = 0;
        total += static_cast<std::uint64_t>(model.state_len) * model.num_classes * model.hidden1 * fp16;
        total += static_cast<std::uint64_t>(model.hidden1) * fp16;
        if (model.normalization == STREAM1_NORM_LAYERNORM) {
            total += 2ULL * static_cast<std::uint64_t>(model.hidden1) * fp16;
        }
        total += static_cast<std::uint64_t>(model.hidden1) * model.hidden2 * fp16;
        total += static_cast<std::uint64_t>(model.hidden2) * fp16;
        if (model.normalization == STREAM1_NORM_LAYERNORM) {
            total += 2ULL * static_cast<std::uint64_t>(model.hidden2) * fp16;
        }
        total += 2ULL * static_cast<std::uint64_t>(model.residual_count) * model.hidden2 * model.hidden2 * fp16;
        total += 2ULL * static_cast<std::uint64_t>(model.residual_count) * model.hidden2 * fp16;
        if (model.normalization == STREAM1_NORM_LAYERNORM) {
            total += 4ULL * static_cast<std::uint64_t>(model.residual_count) * model.hidden2 * fp16;
        }
        total += static_cast<std::uint64_t>(model.hidden2) * model.output_dim * fp16;
        total += static_cast<std::uint64_t>(model.output_dim) * fp16;
        return total;
    }
    case STREAM1_BACKEND_PIECE_TRANSFORMER: {
        std::uint64_t half_values = 0;
        half_values += static_cast<std::uint64_t>(model.max_piece_size) * model.num_classes * model.d_model;
        half_values += static_cast<std::uint64_t>(model.num_pieces) * model.d_model;
        half_values += model.d_model;
        half_values += 4ULL * model.d_model;
        for (std::uint32_t layer = 0; layer < model.transformer_layers; ++layer) {
            half_values += 2ULL * model.d_model;
            half_values += static_cast<std::uint64_t>(model.d_model) * 3ULL * model.d_model;
            half_values += 3ULL * model.d_model;
            half_values += static_cast<std::uint64_t>(model.d_model) * model.d_model;
            half_values += model.d_model;
            half_values += 2ULL * model.d_model;
            half_values += static_cast<std::uint64_t>(model.d_model) * model.ff_dim;
            half_values += model.ff_dim;
            half_values += static_cast<std::uint64_t>(model.ff_dim) * model.d_model;
            half_values += model.d_model;
        }
        half_values += static_cast<std::uint64_t>(model.d_model) * model.output_dim;
        half_values += model.output_dim;
        const std::uint64_t piece_table_bytes =
            static_cast<std::uint64_t>(model.num_pieces) * model.max_piece_size * sizeof(std::uint16_t) +
            static_cast<std::uint64_t>(model.num_pieces) * model.max_piece_size * sizeof(std::uint8_t) +
            static_cast<std::uint64_t>(model.num_pieces) * sizeof(std::uint8_t);
        return half_values * fp16 + piece_table_bytes;
    }
    default:
        throw std::invalid_argument("unsupported Stream1 backend in weight byte estimate");
    }
}
std::uint64_t estimate_read_only_table_bytes() {
    return static_cast<std::uint64_t>(MOVE_COUNT) * STATE_STORAGE_LEN * sizeof(std::uint8_t) +
           sizeof(State128) +
           static_cast<std::uint64_t>(STATE_STORAGE_LEN) * STATE_VALUE_PAD * sizeof(Hash128);
}

std::uint64_t estimate_stream1_scratch_b_micro(
    const RuntimeConfig& config,
    const Stream1ModelConfig& stream1_model) {
    if (stream1_model.backend != STREAM1_BACKEND_PIECE_TRANSFORMER) {
        return config.b_micro;
    }
    const std::uint32_t transformer_micro = env_u32("BEAM_STREAM1_TRANSFORMER_MICRO", config.b_micro);
    if (transformer_micro == 0U || transformer_micro > config.b_micro) {
        throw std::invalid_argument("BEAM_STREAM1_TRANSFORMER_MICRO must be in [1, B_MICRO]");
    }
    return transformer_micro;
}

std::uint64_t estimate_non_static_device_bytes(
    const RuntimeConfig& config,
    const Stream1ModelConfig& stream1_model) {
    const bool torch = env_equals("BEAM_STREAM1_EXECUTOR", "libtorch_eager");
    const auto gather = torch ? mapped_gather_bytes(config) : 0ULL;
    const auto tables = estimate_read_only_table_bytes();
    if (gather > UINT64_MAX - tables) throw std::overflow_error("gather and model tables exceed uint64");
    // Reserve the input on each live stream before the launcher. The model
    // calibration measures forward, which uses its own contiguous inputs.
    if (torch && (env_present("BEAM_BLEND_DIR") || env_present("BEAM_ENSEMBLE_RESERVE_BYTES"))) {
        return tables + gather;
    }
    const std::uint32_t scratch_b_micro = estimate_stream1_scratch_b_micro(config, stream1_model);
    return tables + gather +
           estimate_stream1_weight_bytes(stream1_model) +
           stream1_weights::stream1_scratch_bytes(
               stream1_model,
               scratch_b_micro,
               config.inference_parallelism);
}

std::uint64_t beam_alignment_for(const RuntimeConfig& config) {
    return checked_product(
        static_cast<std::uint64_t>(config.world_size) * config.shard_count,
        config.stream4_batch_alignment, "beam alignment");
}

std::uint64_t ring_slot_candidate_count(const RuntimeConfig& config) {
    return static_cast<std::uint64_t>(config.b_micro) * static_cast<std::uint64_t>(MOVE_COUNT);
}

std::uint64_t aligned_global_beam_width(const RuntimeConfig& config) {
    return round_up(config.user_global_beam_width, beam_alignment_for(config));
}

std::uint32_t set_stream3_batch_from_ring_slots(RuntimeConfig& config, std::uint32_t ring_slot_count) {
    const std::uint64_t slot_candidates = ring_slot_candidate_count(config);
    const std::uint64_t stream3_batch =
        static_cast<std::uint64_t>(ring_slot_count) * slot_candidates;
    if (ring_slot_count == 0U || stream3_batch == 0ULL) {
        throw std::invalid_argument("RING_SLOT_COUNT and STREAM3_BATCH_CANDIDATES must be nonzero");
    }
    config.stream3_batch_candidates = checked_u32(stream3_batch, "stream3_batch_candidates");
    return ring_slot_count;
}

std::uint32_t set_stream3_batch_from_candidates(RuntimeConfig& config, std::uint32_t stream3_batch_candidates) {
    const std::uint64_t slot_candidates = ring_slot_candidate_count(config);
    if (stream3_batch_candidates == 0U || slot_candidates == 0ULL) {
        throw std::invalid_argument("STREAM3_BATCH_CANDIDATES must be nonzero");
    }
    if (static_cast<std::uint64_t>(stream3_batch_candidates) % slot_candidates != 0ULL) {
        throw std::invalid_argument("STREAM3_BATCH_CANDIDATES must be divisible by B_MICRO * MOVE_COUNT");
    }
    const std::uint64_t ring_slot_count = static_cast<std::uint64_t>(stream3_batch_candidates) / slot_candidates;
    if (ring_slot_count == 0ULL) {
        throw std::invalid_argument("derived RING_SLOT_COUNT must be nonzero");
    }
    config.stream3_batch_candidates = stream3_batch_candidates;
    return checked_u32(ring_slot_count, "stream3_ring_slots");
}

std::uint32_t requested_ring_depth() {
    const auto limit = env_u32("BEAM_RING_COUNT_LIMIT", UINT32_MAX);
    if (!limit) throw std::invalid_argument("BEAM_RING_COUNT_LIMIT must be nonzero");
    if (!env_present("BEAM_RING_COUNT")) return std::min(limit, overlap_ring_count);
    const auto depth = required_env_u32("BEAM_RING_COUNT");
    if (!depth || depth > limit)
        throw std::invalid_argument("BEAM_RING_COUNT must be positive and within BEAM_RING_COUNT_LIMIT");
    return depth;
}


// One sweep worth of completed physical-bank jobs. Capacity pressure
// independently forces an exact refresh before another write is admitted.
void set_threshold_period(RuntimeConfig& config) {
    const auto sweep = checked_u32(static_cast<std::uint64_t>(config.shard_count) *
                                   config.shard_buffer_count, "threshold bank count");
    config.global_threshold_update_period_shards = config.world_size > 1U
        ? sweep : env_u32("BEAM_GLOBAL_THRESHOLD_UPDATE_PERIOD_SHARDS", sweep);
}

void set_shard_capacity_from_logical_shard(RuntimeConfig& config) {
    const std::uint64_t logical_shard_size = logical_shard_size_for(config);
    // A round appends the local contribution AND the remote receive slab.
    const auto receive_reserve = owner_receive_credit(config, std::max<std::uint64_t>(
        config.stream3_batch_candidates,
        scaled_round_up(config.stream3_batch_candidates, config.stream5_recv_capacity_scale_ppm)));
    const std::uint64_t owner_batch_reserve = config.stream3_batch_candidates + receive_reserve;
    if (logical_shard_size > UINT64_MAX - owner_batch_reserve)
        throw std::overflow_error("shard writable reserve exceeds uint64");
    const std::uint64_t scaled_capacity =
        std::max<std::uint64_t>(
            logical_shard_size + owner_batch_reserve,
            scaled_round_up(logical_shard_size, config.shard_capacity_scale_ppm));
    if (env_present("BEAM_SHARD_CAPACITY_CANDIDATES")) {
        config.shard_capacity_candidates = env_u32("BEAM_SHARD_CAPACITY_CANDIDATES", 1);
        if (static_cast<std::uint64_t>(config.shard_capacity_candidates) < logical_shard_size) {
            throw std::invalid_argument("BEAM_SHARD_CAPACITY_CANDIDATES must be at least LOGICAL_SHARD_SIZE");
        }
    } else {
        // A fixed flush remains legal when the logical frontier shrinks. Reserve
        // its physical slab explicitly; make_static_memory_plan accounts for it.
        // Without this floor, capacity admission is not monotone: a smaller beam
        // can reject because its derived slab is smaller than the frozen flush.
        const std::uint64_t physical_capacity = std::max<std::uint64_t>(
            scaled_capacity, std::max(config.stream4_batch_candidates,
                                      config.stream4_trigger_candidates));
        config.shard_capacity_candidates = round_up_u32(physical_capacity, config.stream4_batch_alignment);
    }
}

void set_global_spill_capacity(RuntimeConfig& config) {
    if (config.shard_buffer_count > 1U) {
        config.global_spill_capacity = env_u32("BEAM_GLOBAL_SPILL_CAPACITY", 0);
        return;
    }
    const std::uint64_t stream3_batch = static_cast<std::uint64_t>(config.stream3_batch_candidates);
    const std::uint64_t stream4_worker_count =
        static_cast<std::uint64_t>(config.stream4_active_sort_slots);
    const std::uint64_t worker_spill = stream4_worker_count * stream3_batch;
    const std::uint64_t worker_backlog_spill = stream4_worker_count * worker_spill;
    const std::uint64_t scaled_worker_backlog_spill =
        scaled_round_up(worker_backlog_spill, config.global_spill_scale_ppm);
    const std::uint64_t minimum_spill =
        std::max<std::uint64_t>(
            std::max<std::uint64_t>(stream3_batch, worker_spill),
            scaled_worker_backlog_spill);
    if (env_present("BEAM_GLOBAL_SPILL_CAPACITY")) {
        config.global_spill_capacity = env_u32("BEAM_GLOBAL_SPILL_CAPACITY", 1U << 20);
        if (config.global_spill_capacity < minimum_spill) {
            throw std::invalid_argument("BEAM_GLOBAL_SPILL_CAPACITY is below STREAM4 worker backlog spill bound");
        }
    } else {
        config.global_spill_capacity = round_up_u32(minimum_spill, config.stream4_batch_alignment);
    }
}

// Model the scheduling order directly. Multiplying job counts by large
// decimal weights overflowed on wide requests and silently changed the order.
using ScheduleOrder = std::array<std::uint64_t, 9>;
struct RuntimeConfigCandidate {
    RuntimeConfig config;
    StaticMemoryPlan plan;
    std::uint32_t ring_slot_count = 0;
    std::uint32_t preferred_slots = 0;
    std::uint64_t local_frontier_capacity = 0;
    std::uint64_t logical_shard_size = 0;
    std::uint64_t gross_generated_candidates = 0;
    std::uint64_t stream3_jobs_per_depth = 0;
    std::uint64_t stream3_sort_work_units = 0;
    std::uint64_t stream4_input_candidates = 0;
    std::uint64_t stream4_jobs_per_shard = 0;
    std::uint64_t stream4_jobs_per_depth = 0;
    std::uint64_t stream4_waves_per_depth = 0;
    std::uint64_t stream4_sort_work_units = 0;
    ScheduleOrder score{};
    std::uint64_t estimated_required_device_bytes = 0;
};

std::vector<std::uint32_t> ring_slot_count_candidates(
    const RuntimeConfig& config, std::uint64_t mark_candidates, std::uint32_t& resident) {
    if (env_present("BEAM_STREAM3_RING_SLOTS")) {
        resident = required_env_u32("BEAM_STREAM3_RING_SLOTS");
        if (resident == 0U) throw std::invalid_argument("BEAM_STREAM3_RING_SLOTS must be nonzero");
        return {resident};
    }
    const auto configured_min = env_u32("BEAM_MIN_STREAM3_RING_SLOTS", 1);
    const auto configured_max = env_u32("BEAM_MAX_STREAM3_RING_SLOTS", UINT32_MAX);
    if (!configured_min || configured_min > configured_max)
        throw std::invalid_argument("BEAM_MIN_STREAM3_RING_SLOTS/BEAM_MAX_STREAM3_RING_SLOTS invalid");
    const auto first = std::max(configured_min, config.inference_parallelism);
    const auto q = ring_slot_candidate_count(config);
    // A single transaction must fit one bank and the A/B union must fit
    // signed CUB counts. Additional empty submissions buy no useful work.
    const auto submissions = ceil_div_u64(
        ceil_div_u64(config.user_global_beam_width, config.world_size), config.b_micro);
    const auto last = std::min<std::uint64_t>({configured_max,
        std::max<std::uint64_t>(first, submissions), (std::numeric_limits<int>::max() / 2U) / q});
    if (first > last) return {};
    // The first full grid of mark_counts is a concurrency target. Do not
    // insist on a whole grid if the local frontier has less work.
    resident = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        last, std::max<std::uint64_t>(first, ceil_div_u64(mark_candidates, q))));
    // A cold set of scale changes and the exact wave, not an admission
    // boundary. The measured tuner can supply interior values explicitly.
    std::vector<std::uint32_t> slots{resident, static_cast<std::uint32_t>(last)};
    for (std::uint64_t n = first; n < last; n *= 2ULL)
        slots.push_back(static_cast<std::uint32_t>(n));
    std::sort(slots.begin(), slots.end());
    slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
    return slots;
}

std::vector<std::uint32_t> shard_count_candidates(
    const RuntimeConfig& config, std::uint64_t device_bytes) {
    if (env_present("BEAM_SHARD_COUNT")) {
        const auto count = required_env_u32("BEAM_SHARD_COUNT");
        if (!count) throw std::invalid_argument("BEAM_SHARD_COUNT must be nonzero");
        return {count};
    }
    const auto first = env_u32("BEAM_MIN_SHARD_COUNT", config.stream4_active_sort_slots);
    const auto limit = env_u32("BEAM_MAX_SHARD_COUNT", UINT32_MAX);
    if (!first || !limit || (first > limit && env_present("BEAM_MIN_SHARD_COUNT")))
        throw std::invalid_argument("BEAM_MIN_SHARD_COUNT/BEAM_MAX_SHARD_COUNT invalid");
    // bytes_streams allocates two score histograms per bank per logical
    // shard. The same live arena contains a frontier and both survivor banks.
    const auto parents = ceil_div_u64(config.user_global_beam_width, config.world_size);
    const auto banks = static_cast<std::uint64_t>(config.shard_buffer_count);
    const auto required = sizeof(State128) + banks * sizeof(CandidateMeta);
    if (parents > device_bytes / required) return {};
    const auto remaining = device_bytes - parents * required;
    const auto hist = banks * 2ULL * sizeof(std::uint32_t) * SCORE_BIN_COUNT;
    // Each automatic bank also has to take a local submission and the
    // receive credit. Tighter staging can only increase this lower bound.
    const auto q = ring_slot_candidate_count(config);
    const auto minimum_write = env_present("BEAM_SHARD_CAPACITY_CANDIDATES") ? 0ULL :
        q * (config.world_size > 1U ? 2ULL : 1ULL);
    const auto per_shard = hist + banks * minimum_write * sizeof(CandidateMeta);
    const auto last = std::min<std::uint64_t>({limit, UINT32_MAX / banks, remaining / per_shard});
    if (first > last) return {};
    std::vector<std::uint32_t> shards;
    shards.reserve(last - first + 1ULL);
    for (std::uint32_t s = first; s <= last; ++s) shards.push_back(s);
    return shards;
}

std::vector<std::uint32_t> stream4_batch_candidates(
    const RuntimeConfig& base,
    std::uint64_t logical_shard_size,
    std::uint32_t ring_slot_count,
    std::uint32_t stream4_flow_scale_ppm,
    const Stream4Residency& resident) {
    const std::uint64_t stream3_batch =
        static_cast<std::uint64_t>(ring_slot_count) * ring_slot_candidate_count(base);
    if (env_present("BEAM_STREAM4_BATCH_CANDIDATES")) {
        const std::uint32_t batch = env_u32("BEAM_STREAM4_BATCH_CANDIDATES", 65536);
        if (batch == 0U) {
            throw std::invalid_argument("BEAM_STREAM4_BATCH_CANDIDATES must be nonzero");
        }
        if (batch % base.stream4_batch_alignment != 0U) {
            throw std::invalid_argument("BEAM_STREAM4_BATCH_CANDIDATES must be aligned to STREAM4_BATCH_ALIGNMENT");
        }
        return {batch};
    }

    const std::uint64_t min_batch =
        env_u64("BEAM_MIN_STREAM4_BATCH_CANDIDATES", base.stream4_batch_alignment);
    const std::uint64_t max_batch = std::min<std::uint64_t>(
        env_u64("BEAM_MAX_STREAM4_BATCH_CANDIDATES", std::max(logical_shard_size, stream3_batch)),
        static_cast<std::uint64_t>(std::numeric_limits<int>::max() / 2));
    if (!min_batch) throw std::invalid_argument("BEAM_MIN_STREAM4_BATCH_CANDIDATES must be nonzero");
    if (min_batch > max_batch) {
        return {};
    }

    // Without a pinned capacity, trigger or minimum job count the slab is
    // already >= max(logical, transaction). All legal default flushes cost
    // the same storage. Job count decreases with the trigger, then sort work
    // and batch units are nondecreasing. The first aligned trigger on the
    // final job-count plateau therefore attains the cold optimum.
    if (!env_present("BEAM_STREAM4_TRIGGER_CANDIDATES") &&
        !env_present("BEAM_SHARD_CAPACITY_CANDIDATES") &&
        !env_present("BEAM_MIN_STREAM4_JOBS_PER_SHARD") &&
        !env_present("BEAM_MAX_STREAM4_BATCH_CANDIDATES")) {
        const auto unit = base.stream4_batch_alignment;
        const auto largest = (max_batch / unit) * unit;
        if (largest < min_batch || largest == 0) return {};
        const auto per_shard = ceil_div_u64(
            estimated_stream4_input_candidates_per_depth(base, stream4_flow_scale_ppm), base.shard_count);
        const auto jobs = ceil_div_u64(per_shard, largest);
        return {round_up_u32(std::max(min_batch, ceil_div_u64(per_shard, jobs)), unit)};
    }

    const auto rows = estimated_stream4_input_candidates_per_depth(base, stream4_flow_scale_ppm);
    return flush_transitions(min_batch, checked_u32(max_batch, "maximum flush"),
        base.stream4_batch_alignment, ceil_div_u64(rows, base.shard_count), rows,
        resident.concurrent_blocks, env_present("BEAM_STREAM4_TRIGGER_CANDIDATES"));
}

void order_candidate(RuntimeConfigCandidate& out, const Stream4Residency& stream4,
                     std::uint32_t target_jobs, std::uint32_t shards_per_slot) {
    const auto& c = out.config;
    const auto lanes = c.stream4_active_sort_slots;
    const auto jobs = out.stream4_jobs_per_depth;
    // Every threshold pass visits the physical capacity, including empty
    // tails. Independent launches cannot fit more resident blocks than the
    // device admits. These are work estimates, not timing observations.
    const auto grid = ceil_div_u64(c.shard_capacity_candidates, stream4_mark_threads);
    auto waves = std::max(ceil_div_u64(jobs, lanes), out.stream4_jobs_per_shard);
    if (stream4.blocks_per_wave) {
        const auto blocks = checked_product(jobs, grid, "Stream4 mark work");
        waves = std::max(waves, ceil_div_u64(blocks, stream4.blocks_per_wave));
    }
    const auto distance = [](std::uint64_t value, std::uint64_t target) {
        if (!target) return std::uint64_t{0};  // caller did not request a locality target
        return value > target ? value - target : target - value;
    };
    out.stream4_waves_per_depth = waves;
    out.score = {waves, jobs, out.stream3_jobs_per_depth,
                 out.stream4_sort_work_units, out.stream3_sort_work_units,
                 ceil_div_u64(c.stream4_batch_candidates, c.stream3_batch_candidates),
                 distance(out.stream4_jobs_per_shard, target_jobs),
                 distance(c.shard_count, static_cast<std::uint64_t>(shards_per_slot) * lanes),
                 c.ring_count};
}

bool try_make_candidate(
    const RuntimeConfig& base,
    std::uint32_t shard_count,
    std::uint32_t stream4_batch,
    std::uint32_t ring_slot_count,
    std::uint32_t min_stream4_jobs_per_shard,
    std::uint32_t target_stream4_jobs_per_shard,
    std::uint32_t target_shards_per_sort_slot,
    std::uint32_t stream4_flow_scale_ppm,
    std::uint32_t pool_depth,
    const Stream4Residency& stream4,
    bool pinned_sort,
    RuntimeConfigCandidate& out) {
    RuntimeConfig config = base;
    config.shard_count = shard_count;
    set_threshold_period(config);
    config.stream4_batch_candidates = stream4_batch;
    config.stream4_trigger_candidates = env_u32("BEAM_STREAM4_TRIGGER_CANDIDATES", stream4_batch);
    if (config.stream4_trigger_candidates == 0U) {
        throw std::invalid_argument("BEAM_STREAM4_TRIGGER_CANDIDATES must be nonzero");
    }
    set_stream3_batch_from_ring_slots(config, ring_slot_count);
    if (config.inference_parallelism > ring_slot_count) {
        return false;
    }
    config.ring_count = useful_ring_count(config, ring_slot_count, pool_depth);
    if (!config.ring_count) return false;
    set_global_spill_capacity(config);
    set_shard_capacity_from_logical_shard(config);
    if (config.stream4_batch_candidates > config.shard_capacity_candidates ||
        config.stream4_trigger_candidates > config.shard_capacity_candidates) {
        return false;
    }
    if (config.stream3_batch_candidates > config.shard_capacity_candidates) {
        return false;
    }

    // A/B must also fit a single signed CUB union, even if pressure is rare.
    if (config.shard_capacity_candidates > std::numeric_limits<int>::max() / 2U)
        return false;

    const std::uint64_t local_capacity = local_frontier_capacity(config);
    const std::uint64_t logical_shard = ceil_div_u64(local_capacity, shard_count);
    const std::uint64_t gross_candidates = gross_generated_candidates_per_depth(config);
    const std::uint64_t stream3_jobs = estimated_stream3_jobs_per_depth(config);
    const std::uint64_t stream3_sort_work =
        estimated_sort_work_units(gross_candidates, config.stream3_batch_candidates);
    const std::uint64_t stream4_input =
        estimated_stream4_input_candidates_per_depth(config, stream4_flow_scale_ppm);
    const std::uint64_t stream4_jobs_per_shard =
        estimated_stream4_jobs_per_shard(config, stream4_flow_scale_ppm);
    if (stream4_jobs_per_shard < min_stream4_jobs_per_shard &&
        stream4_input > config.stream4_batch_candidates) {
        return false;
    }
    const std::uint64_t stream4_jobs = estimated_stream4_jobs_per_depth(config, stream4_flow_scale_ppm);
    if (!pinned_sort)
        config.stream4_active_sort_slots =
            covering_sort_slots(shard_count, config.shard_capacity_candidates, stream4);
    out.preferred_slots = config.stream4_active_sort_slots;
    out.config = config;
    out.ring_slot_count = ring_slot_count;
    out.local_frontier_capacity = local_capacity;
    out.logical_shard_size = logical_shard;
    out.gross_generated_candidates = gross_candidates;
    out.stream3_jobs_per_depth = stream3_jobs;
    out.stream3_sort_work_units = stream3_sort_work;
    out.stream4_input_candidates = stream4_input;
    out.stream4_jobs_per_shard = stream4_jobs_per_shard;
    out.stream4_jobs_per_depth = stream4_jobs;
    out.stream4_sort_work_units = estimated_sort_work_units(stream4_input, config.shard_capacity_candidates);
    order_candidate(out, stream4, target_stream4_jobs_per_shard, target_shards_per_sort_slot);
    return true;
}

void fill_runtime_config_build_estimates(
    RuntimeConfigBuild& build,
    const Stream1ModelConfig& stream1_model,
    std::uint32_t stream4_flow_scale_ppm,
    std::uint64_t free_before_bytes) {
    build.plan = make_static_memory_plan(build.config);
    build.stream4_flow_scale_ppm = stream4_flow_scale_ppm;
    build.gross_candidates_per_depth_est = gross_generated_candidates_per_depth(build.config);
    build.stream3_jobs_per_depth_est = estimated_stream3_jobs_per_depth(build.config);
    build.stream3_sort_work_units_est =
        estimated_sort_work_units(build.gross_candidates_per_depth_est, build.config.stream3_batch_candidates);
    build.stream4_input_candidates_per_depth_est =
        estimated_stream4_input_candidates_per_depth(build.config, stream4_flow_scale_ppm);
    build.stream4_jobs_per_shard_est =
        estimated_stream4_jobs_per_shard(build.config, stream4_flow_scale_ppm);
    build.stream4_jobs_per_depth_est =
        estimated_stream4_jobs_per_depth(build.config, stream4_flow_scale_ppm);
    build.stream4_waves_per_depth_est =
        ceil_div_u64(build.stream4_jobs_per_depth_est, build.config.stream4_active_sort_slots);
    build.stream4_sort_work_units_est =
        estimated_sort_work_units(
            build.stream4_input_candidates_per_depth_est,
            build.config.stream4_batch_candidates);
    build.estimated_non_static_device_bytes =
        estimate_non_static_device_bytes(build.config, stream1_model);
    build.estimated_required_device_bytes =
        static_cast<std::uint64_t>(build.plan.total_device_bytes) +
        build.estimated_non_static_device_bytes;
    if (build.estimated_required_device_bytes > build.gpu_budget_bytes) {
        throw std::runtime_error(
            "manual runtime config exceeds GPU budget: required=" +
            std::to_string(build.estimated_required_device_bytes) +
            " budget=" + std::to_string(build.gpu_budget_bytes) +
            " free_before=" + std::to_string(free_before_bytes) +
            " headroom=" + std::to_string(build.gpu_headroom_bytes));
    }
}

RuntimeConfigBuild build_manual_runtime_config(
    RuntimeConfig base,
    const Stream1ModelConfig& stream1_model,
    std::uint64_t free_before_bytes,
    std::uint64_t gpu_headroom_bytes,
    std::uint32_t stream4_flow_scale_ppm) {
    RuntimeConfigBuild build;
    build.manual_config = true;
    build.config = base;
    build.gpu_headroom_bytes = gpu_headroom_bytes;
    build.gpu_budget_bytes =
        free_before_bytes > build.gpu_headroom_bytes ? free_before_bytes - build.gpu_headroom_bytes : 0ULL;
    const std::uint32_t requested_stream3_ring_slots = required_env_u32("BEAM_STREAM3_RING_SLOTS");
    build.stream3_ring_slots = requested_stream3_ring_slots;
    build.config.shard_count = required_env_u32("BEAM_SHARD_COUNT");
    set_threshold_period(build.config);
    build.config.shard_buffer_count = env_u32("BEAM_SHARD_BUFFER_COUNT", 2);
    build.config.stream4_batch_candidates = required_env_u32("BEAM_STREAM4_BATCH_CANDIDATES");
    build.config.stream4_trigger_candidates =
        env_u32("BEAM_STREAM4_TRIGGER_CANDIDATES", build.config.stream4_batch_candidates);
    build.config.shard_capacity_candidates = required_env_u32("BEAM_SHARD_CAPACITY_CANDIDATES");
    build.config.global_spill_capacity =
        build.config.shard_buffer_count > 1U ? env_u32("BEAM_GLOBAL_SPILL_CAPACITY", 0) :
        required_env_u32("BEAM_GLOBAL_SPILL_CAPACITY");
    if (env_present("BEAM_STREAM3_BATCH_CANDIDATES")) {
        build.stream3_ring_slots = set_stream3_batch_from_candidates(
            build.config,
            required_env_u32("BEAM_STREAM3_BATCH_CANDIDATES"));
    } else {
        set_stream3_batch_from_ring_slots(build.config, build.stream3_ring_slots);
    }
    if (build.config.inference_parallelism > build.stream3_ring_slots) {
        throw std::invalid_argument("manual BEAM_STREAM1_CONCURRENCY must be <= effective STREAM3 ring slots");
    }
    if (env_present("BEAM_RING_COUNT")) {
        build.config.ring_count = env_u32("BEAM_RING_COUNT", 1);
    } else {
        build.config.ring_count = useful_ring_count(
            build.config, build.stream3_ring_slots, requested_ring_depth());
    }
    if (build.config.stream4_batch_candidates % build.config.stream4_batch_alignment != 0U) {
        throw std::invalid_argument("manual BEAM_STREAM4_BATCH_CANDIDATES must be aligned to BEAM_STREAM4_BATCH_ALIGNMENT");
    }
    if (build.config.stream4_trigger_candidates == 0U) {
        throw std::invalid_argument("manual BEAM_STREAM4_TRIGGER_CANDIDATES must be nonzero");
    }
    if (build.config.shard_capacity_candidates < logical_shard_size_for(build.config)) {
        throw std::invalid_argument("manual BEAM_SHARD_CAPACITY_CANDIDATES must be at least LOGICAL_SHARD_SIZE");
    }
    if (build.config.stream4_batch_candidates > build.config.shard_capacity_candidates) {
        throw std::invalid_argument("manual BEAM_STREAM4_BATCH_CANDIDATES must not exceed BEAM_SHARD_CAPACITY_CANDIDATES");
    }
    if (build.config.stream4_trigger_candidates > build.config.shard_capacity_candidates) {
        throw std::invalid_argument("manual BEAM_STREAM4_TRIGGER_CANDIDATES must not exceed BEAM_SHARD_CAPACITY_CANDIDATES");
    }
    if (build.config.stream3_batch_candidates > build.config.shard_capacity_candidates) {
        throw std::invalid_argument("manual STREAM3_BATCH_CANDIDATES must not exceed BEAM_SHARD_CAPACITY_CANDIDATES");
    }
    if (build.config.shard_buffer_count != 2U) {
        throw std::invalid_argument("manual BEAM_SHARD_BUFFER_COUNT must be 2");
    }
    if (build.config.ring_count == 0U) {
        throw std::invalid_argument("manual RING_COUNT must be nonzero");
    }
    fill_runtime_config_build_estimates(build, stream1_model, stream4_flow_scale_ppm, free_before_bytes);
    return build;
}

} // namespace

std::uint64_t mapped_gather_bytes(const RuntimeConfig& config) {
    if (!config.single_frontier) return 0;
    const auto rows = static_cast<std::uint64_t>(config.b_micro) * config.inference_parallelism;
    return checked_product(rows, sizeof(State128), "mapped input for inference lanes");
}

std::uint64_t ceil_div_u64(std::uint64_t numerator, std::uint64_t denominator) {
    if (denominator == 0) {
        throw std::invalid_argument("ceil_div denominator is zero");
    }
    return numerator / denominator + (numerator % denominator != 0ULL);
}

std::uint64_t local_frontier_capacity(const RuntimeConfig& config) {
    return ceil_div_u64(aligned_global_beam_width(config), config.world_size);
}

std::uint64_t logical_shard_size_for(const RuntimeConfig& config) {
    return ceil_div_u64(local_frontier_capacity(config), config.shard_count);
}

std::uint64_t gross_generated_candidates_per_depth(const RuntimeConfig& config) {
    return checked_product(logical_rank_frontier(config.user_global_beam_width, config.world_size, 0),
                           MOVE_COUNT, "generated candidates");
}

std::uint64_t estimated_stream3_jobs_per_depth(const RuntimeConfig& config) {
    return ceil_div_u64(gross_generated_candidates_per_depth(config), config.stream3_batch_candidates);
}

std::uint64_t estimated_stream4_input_candidates_per_depth(
    const RuntimeConfig& config,
    std::uint32_t stream4_flow_scale_ppm) {
    return scaled_round_up(gross_generated_candidates_per_depth(config), stream4_flow_scale_ppm);
}

std::uint64_t estimated_stream4_jobs_per_shard(
    const RuntimeConfig& config,
    std::uint32_t stream4_flow_scale_ppm) {
    const std::uint64_t per_shard_input =
        ceil_div_u64(estimated_stream4_input_candidates_per_depth(config, stream4_flow_scale_ppm), config.shard_count);
    if (config.stream4_trigger_candidates == 0U) {
        throw std::invalid_argument("STREAM4_TRIGGER_CANDIDATES must be nonzero");
    }
    const std::uint64_t trigger =
        std::min<std::uint64_t>(config.stream4_trigger_candidates, config.shard_capacity_candidates);
    return ceil_div_u64(per_shard_input, trigger);
}

std::uint64_t estimated_stream4_jobs_per_depth(
    const RuntimeConfig& config,
    std::uint32_t stream4_flow_scale_ppm) {
    return static_cast<std::uint64_t>(config.shard_count) *
           estimated_stream4_jobs_per_shard(config, stream4_flow_scale_ppm);
}

std::uint64_t estimated_sort_work_units(std::uint64_t items, std::uint64_t batch) {
    return checked_product(items, std::max<std::uint64_t>(ceil_log2_u64(batch), 1ULL), "sort work");
}

static RuntimeConfigBuild build_runtime_layout(
    std::uint64_t beam,
    std::uint32_t world_size,
    std::uint32_t local_rank,
    const Stream1ModelConfig& stream1_model,
    std::uint64_t free_before_bytes,
    std::uint64_t stream3_resident_candidates,
    bool compact_history_storage,
    Stream4Residency stream4,
    std::uint32_t selected_rows,
    std::uint64_t observed_charge,
    bool cohort_shared,
    std::uint32_t cohort_shards,
    bool direct_history,
    const native_capacity::FrontierFloor* single,
    bool freeze_exchange, bool ordinal_placement, native_capacity::ScheduleCursor* cursor = nullptr) {
    RuntimeConfigBuild build;
    RuntimeConfig& config = build.config;
    config.user_global_beam_width = beam;
    config.world_size = world_size;
    config.local_rank = local_rank;
    config.compact_history_storage = compact_history_storage;
    // The donor layout is private to each rank. A wide reference can
    // still send the same direct wire across all ranks.
    config.compact_final_selection = world_size > 1U && direct_history && compact_history_storage &&
        env_u32("BEAM_COMPACT_FINAL_SELECTION", 1U) != 0U;
    const auto stream1_row_budget = selected_rows ? selected_rows : env_u32("BEAM_B_MICRO", 8192);
    config.b_micro = stream1_parent_batch_from_row_budget(stream1_row_budget, stream1_model);
    config.stream4_batch_alignment =
        env_present("BEAM_STREAM4_BATCH_ALIGNMENT")
            ? env_u32("BEAM_STREAM4_BATCH_ALIGNMENT", 1024)
            : env_u32("BEAM_STREAM4_BATCH_CANDIDATES_PER_SHARD_UNIT", 1024);
    const bool pinned_sort = env_present("BEAM_STREAM4_ACTIVE_SORT_SLOTS");
    config.stream4_active_sort_slots = env_u32("BEAM_STREAM4_ACTIVE_SORT_SLOTS", 1);
    config.inference_parallelism = env_u32("BEAM_STREAM1_CONCURRENCY", 1);
    config.shard_buffer_count = env_u32("BEAM_SHARD_BUFFER_COUNT", 2);
    // By default the batch, receive and flush limits set the extra capacity.
    // A caller may request a larger floor as a scale of the logical quota.
    config.shard_capacity_scale_ppm = env_u32("BEAM_SHARD_CAPACITY_SCALE_PPM", 1'000'000);
    config.global_spill_scale_ppm = env_u32("BEAM_GLOBAL_SPILL_SCALE_PPM", 2'000'000);
    const auto tiled = env_u32("BEAM_STREAM3_OWNER_TILED", 0);
    const auto shared = env_u32("BEAM_STREAM5_SHARED_SLOT", 0);
    if (tiled > 1 || shared > 1)
        throw std::invalid_argument("owner tiling and shared Stream5 slot switches must be 0 or 1");
    config.stream3_owner_tiled = world_size > 1 && tiled;
    if (cohort_shared && (world_size < 2 || (env_present("BEAM_STREAM5_SHARED_SLOT") && !shared)))
        throw std::invalid_argument("cohort cannot override a private Stream5 pin");
    config.stream5_shared_slot = world_size > 1 && (shared || cohort_shared);
    const auto compact_wire = env_u32("BEAM_STREAM5_COMPACT_WIRE", 0);
    if (compact_wire > 1U) throw std::invalid_argument("BEAM_STREAM5_COMPACT_WIRE must be 0 or 1");
    config.stream5_compact_wire = world_size > 1 && compact_wire;
    config.stream5_recv_capacity_scale_ppm = env_u32("BEAM_STREAM5_RECV_CAPACITY_SCALE_PPM",
        1'000'000);
    config.final_materialize_chunk_candidates = env_u32("BEAM_FINAL_MATERIALIZE_CHUNK_CANDIDATES", 0);
    const auto frontier = env_u32("BEAM_SINGLE_FRONTIER", 0U);
    if (frontier > 1U || (single && env_present("BEAM_SINGLE_FRONTIER") && !frontier))
        throw std::invalid_argument("BEAM_SINGLE_FRONTIER must be 0 or 1 and cannot be overridden");
    config.single_frontier = single || frontier;
    config.direct_ordinal = ordinal_placement && config.single_frontier && config.compact_final_selection;
    config.automatic_ordinal_packets = config.direct_ordinal &&
        !env_present("BEAM_FINAL_MATERIALIZE_EXCHANGE_SCALE_PPM");
    const auto reuse_banks = env_u32("BEAM_REUSE_RETIRED_SURVIVORS", 1U);
    if (reuse_banks > 1U) throw std::invalid_argument("BEAM_REUSE_RETIRED_SURVIVORS must be 0 or 1");
    config.reuse_retired_survivors = reuse_banks != 0U;
    const std::uint32_t default_final_exchange_scale_ppm =
        config.automatic_ordinal_packets ? 1'000'000U :
        world_size > UINT32_MAX / 1'000'000U ? UINT32_MAX : world_size * 1'000'000U;
    config.final_materialize_exchange_scale_ppm =
        env_u32("BEAM_FINAL_MATERIALIZE_EXCHANGE_SCALE_PPM", default_final_exchange_scale_ppm);
    config.solved_result_capacity = env_u32("BEAM_SOLVED_RESULT_CAPACITY", config.solved_result_capacity);
    config.solve_bucket_gather_scratch_bytes =
        env_u64("BEAM_SOLVE_BUCKET_GATHER_SCRATCH_BYTES", 0);
    // A cold layout is provisional until loaded. The session feeds back the
    // largest observed startup cost outside static storage and the model.
    // An explicitly requested reserve also applies to single-shot launches.
    build.gpu_headroom_bytes = std::max<std::uint64_t>(observed_charge, env_u64("BEAM_GPU_HEADROOM_BYTES", 0ULL));
    build.gpu_budget_bytes =
        free_before_bytes > build.gpu_headroom_bytes ? free_before_bytes - build.gpu_headroom_bytes : 0ULL;
    if (config.b_micro == 0U || config.inference_parallelism == 0U ||
        config.stream4_batch_alignment == 0U ||
        config.stream4_active_sort_slots == 0U || config.shard_buffer_count != 2U ||
        config.shard_capacity_scale_ppm == 0U ||
        config.global_spill_scale_ppm == 0U || config.stream5_recv_capacity_scale_ppm == 0U ||
        config.final_materialize_exchange_scale_ppm == 0U) {
        throw std::invalid_argument("B_MICRO, STREAM1_CONCURRENCY, STREAM4_ACTIVE_SORT_SLOTS, STREAM4_BATCH_ALIGNMENT, SHARD_BUFFER_COUNT, and capacity/spill scale values must be valid");
    }

    const std::uint32_t min_stream4_jobs_per_shard =
        env_u32("BEAM_MIN_STREAM4_JOBS_PER_SHARD", 1);
    const std::uint32_t target_stream4_jobs_per_shard =
        env_u32("BEAM_TARGET_STREAM4_JOBS_PER_SHARD", 0);
    const std::uint32_t target_shards_per_sort_slot =
        env_u32("BEAM_TARGET_SHARDS_PER_SORT_SLOT", 0);
    // Balanced unfiltered flow is the aggregate generated mass divided by
    // ranks. It is a cold estimate, never a bound on a skewed receiver.
    const std::uint32_t stream4_flow_scale_ppm =
        env_u32("BEAM_STREAM4_FLOW_SCALE_PPM", 1'000'000);
    if (min_stream4_jobs_per_shard == 0U || stream4_flow_scale_ppm == 0U ||
        (env_present("BEAM_TARGET_STREAM4_JOBS_PER_SHARD") && !target_stream4_jobs_per_shard) ||
        (env_present("BEAM_TARGET_SHARDS_PER_SORT_SLOT") && !target_shards_per_sort_slot)) {
        throw std::invalid_argument("BEAM_*STREAM4_JOBS_PER_SHARD, BEAM_TARGET_SHARDS_PER_SORT_SLOT, and BEAM_STREAM4_FLOW_SCALE_PPM must be nonzero");
    }
    if (env_equals("BEAM_RUNTIME_CONFIG_MODE", "manual") || env_present("BEAM_MANUAL_CONFIG")) {
        return build_manual_runtime_config(
            config,
            stream1_model,
            free_before_bytes,
            build.gpu_headroom_bytes,
            stream4_flow_scale_ppm);
    }
    build.estimated_non_static_device_bytes = estimate_non_static_device_bytes(config, stream1_model);
    const auto ring_slots_options = ring_slot_count_candidates(
        config, stream3_resident_candidates, build.resident_staging_slots);

    if (ring_slots_options.empty()) {
        throw std::runtime_error("no runtime config fits GPU/final-layout budget: no signed CUB transaction");
    }
    const auto depth = requested_ring_depth();
    // Work and the physical pipeline determine possible overlap *before*
    // a large transaction can collapse all submissions into a single group.
    build.preferred_ring_count = build.resident_staging_slots
        ? useful_ring_count(config, build.resident_staging_slots, std::min(depth, overlap_ring_count))
        : 0U;
    // A layout with a different flush can have a smaller covering grid.
    // It cannot erase the concurrency target that motivated the rescue.
    if (single) {
        build.preferred_ring_count = std::max(build.preferred_ring_count, single->rings);
        build.resident_staging_slots = std::max(build.resident_staging_slots, single->staging);
    }
    const bool restore = single && single->shards;
    const auto shortfall = [&](const RuntimeConfigCandidate& c) {
        return c.ring_slot_count < build.resident_staging_slots ||
               c.config.ring_count < build.preferred_ring_count ||
               c.config.stream4_active_sort_slots < c.preferred_slots;
    };
    const auto order = [&](const RuntimeConfigCandidate& c) {
        return std::make_pair(shortfall(c), c.score);
    };
    RuntimeConfigCandidate best{};
    bool found = false;
    const auto fits = [&](RuntimeConfigCandidate& c) {
        const auto& layout = c.config;
        const auto per_rank = ceil_div_u64(beam, world_size);
        // An oversized staged request sort rules out just this pair.
        // Smaller staging or the direct single-frontier retry can still fit.
        if (!final_request_sort_fits(layout, per_rank)) return false;
        const auto banks = static_cast<std::uint64_t>(layout.shard_count) * layout.shard_buffer_count;
        const auto bytes_per_bank =
            static_cast<std::uint64_t>(layout.shard_capacity_candidates) * sizeof(CandidateMeta) +
            2ULL * sizeof(std::uint32_t) * SCORE_BIN_COUNT;
        const auto budget = build.gpu_budget_bytes;
        if (per_rank > budget / sizeof(State128) ||
            banks > (budget - per_rank * sizeof(State128)) / bytes_per_bank) return false;
        // No overflow from a caller-supplied queue length, even before
        // constructing the full arena. Scores and hashes are both live.
        const auto one_ring = static_cast<std::uint64_t>(layout.stream3_batch_candidates) *
                              (sizeof(Hash128) + sizeof(std::uint32_t));
        if (layout.ring_count > budget / one_ring) return false;
        c.plan = make_static_memory_plan(layout);
        const auto arena = static_cast<std::uint64_t>(c.plan.total_device_bytes);
        if (arena > budget || build.estimated_non_static_device_bytes > budget - arena) return false;
        c.estimated_required_device_bytes = arena + build.estimated_non_static_device_bytes;
        return true;
    };
    const auto consider = [&](RuntimeConfigCandidate& c, bool rescue) {
        if ((rescue || restore) && shortfall(c)) return;
        // On disagreement use the common work order at the preferred
        // lane count. Local CUB bytes affect membership only. For one
        // shape, adding lanes cannot increase the ordered key. The
        // ordinary pass keeps its existing local memory tie-break.
        const auto desired = c.score;
        const auto key = [&] {
            const auto& x = c.config;
            const auto pair = [](std::uint32_t a, std::uint32_t b) {
                return (static_cast<std::uint64_t>(a) << 32) | b;
            };
            native_capacity::PlanVote value{};
            value[1] = (static_cast<std::uint64_t>(shortfall(c)) << 1) | x.stream5_shared_slot;
            static_assert(std::tuple_size<ScheduleOrder>::value + 4 == std::tuple_size<decltype(value)>::value);
            std::copy(desired.begin(), desired.end(), value.begin() + 2);
            // Ring depth is the last member of ScheduleOrder.
            value[11] = pair(x.shard_count, c.ring_slot_count);
            value[12] = pair(x.stream4_batch_candidates, UINT32_MAX - x.stream4_active_sort_slots);
            return value;
        };
        if (cursor) {
            if (key() < cursor->lower) {
                if (restore || pinned_sort) return;
                auto hi = c.config.stream4_active_sort_slots;
                c.config.stream4_active_sort_slots = 1;
                if (key() < cursor->lower) return;
                auto lo = 1U;
                while (hi - lo > 1) {
                    const auto mid = lo + (hi - lo) / 2;
                    c.config.stream4_active_sort_slots = mid;
                    if (key() >= cursor->lower) lo = mid;
                    else hi = mid;
                }
                c.config.stream4_active_sort_slots = lo;
            }
            if (found && key() >= cursor->selected) return;
        } else if (found && order(c) > order(best)) return;
        if (!fits(c)) {
            if (rescue || restore || pinned_sort || c.config.stream4_active_sort_slots <= 1 ||
                (found && !shortfall(best))) return;
            // With fixed slab and queue the extra slots repeat the same
            // scratch layout. Find the largest in-budget fallback for fixed K.
            // The original target is still visible to the width selector.
            auto upper = c.config.stream4_active_sort_slots;
            c.config.stream4_active_sort_slots = 1;
            if (!fits(c)) return;
            RuntimeConfigCandidate admitted = c;
            while (upper - admitted.config.stream4_active_sort_slots > 1) {
                auto lo = admitted.config.stream4_active_sort_slots;
                c.config.stream4_active_sort_slots = lo + (upper - lo) / 2;
                if (fits(c)) admitted = c;
                else upper = c.config.stream4_active_sort_slots;
            }
            c = admitted;
        }
        if (c.config.stream4_active_sort_slots != c.preferred_slots)
            order_candidate(c, stream4, target_stream4_jobs_per_shard, target_shards_per_sort_slot);
        if (cursor) {
            const auto nomination = key();
            if (!found || nomination < cursor->selected) {
                cursor->selected = nomination;
                best = c;
                found = true;
            }
            return;
        }
        if (!found || order(c) < order(best) ||
            (order(c) == order(best) &&
             c.estimated_required_device_bytes < best.estimated_required_device_bytes)) {
            best = c;
            found = true;
        }
    };
    const auto shards = shard_count_candidates(config, build.gpu_budget_bytes);
    const auto max_slots = pinned_sort ? config.stream4_active_sort_slots :
        covering_sort_slots(UINT32_MAX, checked_u32(ring_slot_candidate_count(config), "ring slot"), stream4);
    const auto visit = [&](std::uint32_t pool, bool rescue = false) {
        RuntimeConfig base = config;
        if (rescue) base.stream5_shared_slot = true;
        // Freeze the ordinary winner before visiting any more candidates.
        // The cutoff tie order includes (rank, logical shard, hash). If no
        // ordinary layout fit, only the caller's shard constraints apply.
        const bool preserve = rescue && found;
        const auto prior = best.config;
        // A pressure-induced sort reduction is not a new target. The
        // exchange retry and the frontier retry both inherit the full goal.
        const auto required_sort = std::max(restore ? single->sort : 0U,
                                            preserve ? best.preferred_slots : 0U);
        for (const auto shard_count : shards) {
            if (cohort_shards && shard_count != cohort_shards) continue;
            if (preserve && shard_count != prior.shard_count) continue;
            // At least S jobs and ceil(S / max_slots) serialized launches.
            // A larger grid can only lower the number of slots needed.
            if (found && !shortfall(best)) {
                const auto floor = ceil_div_u64(shard_count, max_slots);
                if (floor > best.stream4_waves_per_depth ||
                    (floor == best.stream4_waves_per_depth && shard_count > best.stream4_jobs_per_depth))
                    break;
            }
            base.shard_count = shard_count;
            const auto logical_shard = logical_shard_size_for(base);
            for (const auto staging : ring_slots_options) {
                if (found && !shortfall(best) &&
                    (staging < build.resident_staging_slots ||
                     useful_ring_count(base, staging, pool) < build.preferred_ring_count))
                    continue;
                for (const auto batch : stream4_batch_candidates(base, logical_shard, staging, stream4_flow_scale_ppm, stream4)) {
                    RuntimeConfigCandidate c;
                    if (!try_make_candidate(base, shard_count, batch, staging,
                            min_stream4_jobs_per_shard, target_stream4_jobs_per_shard,
                            target_shards_per_sort_slot, stream4_flow_scale_ppm,
                            pool, stream4, pinned_sort, c)) continue;
                    if (c.preferred_slots < required_sort) {
                        if (pinned_sort || required_sort > shard_count) continue;
                        c.preferred_slots = c.config.stream4_active_sort_slots = required_sort;
                        order_candidate(c, stream4, target_stream4_jobs_per_shard, target_shards_per_sort_slot);
                    }
                    if (preserve && (c.config.ring_count < prior.ring_count ||
                                     c.config.stream4_active_sort_slots < prior.stream4_active_sort_slots))
                        continue;
                    consider(c, rescue);
                }
            }
        }
    };
    visit(depth);
    if ((!found || cursor) && depth > 1 && !env_present("BEAM_RING_COUNT")) visit(1);

    // Stream3 and its remote collection drain before the next Stream3
    // launch. Sharing that slot leaves the inference rings independent.
    // W > 2 already uses source-ordered waves. At W == 2 the only peer
    // sends at most one local transaction, exactly the receive credit.
    // Only a full schedule can replace the ordinary memory fallback.
    if (!freeze_exchange && world_size > 1 && !config.stream5_shared_slot && !env_present("BEAM_STREAM5_SHARED_SLOT") &&
        (!found || shortfall(best))) {
        // The ordered pass must see the same family of controls even
        // if a better private candidate fits only on this rank.
        if (!cursor) visit(depth, true);
        if (!found || cursor) {
            // No private fallback exists. Fixed K still permits an
            // in-budget serial schedule. The max path checks the actual
            // staging, ring and sort counts against the original targets.
            config.stream5_shared_slot = true;
            visit(depth);
            if ((!found || cursor) && depth > 1 && !env_present("BEAM_RING_COUNT")) visit(1);
        }
    }

    if (!found) {
        throw std::runtime_error(
            "no runtime config fits GPU/final-layout budget: budget=" +
            std::to_string(build.gpu_budget_bytes) +
            " free_before=" + std::to_string(free_before_bytes) +
            " headroom=" + std::to_string(build.gpu_headroom_bytes));
    }
    build.preferred_sort_slots = best.preferred_slots;
    build.preferred_staging_slots = build.resident_staging_slots;
    build.config = best.config;
    build.plan = best.plan;
    build.stream3_ring_slots = best.ring_slot_count;
    build.estimated_required_device_bytes = best.estimated_required_device_bytes;
    build.gross_candidates_per_depth_est = best.gross_generated_candidates;
    build.stream3_jobs_per_depth_est = best.stream3_jobs_per_depth;
    build.stream3_sort_work_units_est = best.stream3_sort_work_units;
    build.stream4_flow_scale_ppm = stream4_flow_scale_ppm;
    build.stream4_input_candidates_per_depth_est = best.stream4_input_candidates;
    build.stream4_jobs_per_shard_est = best.stream4_jobs_per_shard;
    build.stream4_jobs_per_depth_est = best.stream4_jobs_per_depth;
    build.stream4_waves_per_depth_est = best.stream4_waves_per_depth;
    build.stream4_sort_work_units_est = best.stream4_sort_work_units;
    return build;
}

RuntimeConfigBuild build_runtime_config_from_budget(
    std::uint64_t beam,
    std::uint32_t world_size,
    std::uint32_t local_rank,
    const Stream1ModelConfig& stream1_model,
    std::uint64_t free_before_bytes,
    std::uint64_t stream3_resident_candidates,
    bool compact_history_storage,
    Stream4Residency stream4,
    std::uint32_t selected_rows,
    std::uint64_t observed_charge,
    bool cohort_shared,
    std::uint32_t cohort_shards,
    bool direct_history,
    const native_capacity::PlanGather& gather,
    const RuntimeConfigBuild* failed_startup,
    bool ordinal_placement) {
    const bool manual = env_equals("BEAM_RUNTIME_CONFIG_MODE", "manual") || env_present("BEAM_MANUAL_CONFIG");
    const bool may_reuse = !manual && !env_present("BEAM_SINGLE_FRONTIER");
    const bool may_share = !manual && world_size > 1 && !cohort_shared && !env_present("BEAM_STREAM5_SHARED_SLOT");
    const auto layout = [&](bool shared, std::uint32_t shards, const native_capacity::FrontierFloor* single,
                            native_capacity::ScheduleCursor* cursor) {
        return build_runtime_layout(beam, world_size, local_rank, stream1_model, free_before_bytes,
            stream3_resident_candidates, compact_history_storage, stream4, selected_rows,
            observed_charge, cohort_shared || shared, cohort_shards ? cohort_shards : shards,
            direct_history, single, failed_startup != nullptr, ordinal_placement, cursor);
    };
    const auto make = [&](bool shared, std::uint32_t shards, const native_capacity::FrontierFloor* single) {
        return layout(shared, shards, single, nullptr);
    };
    native_capacity::ScheduleSearch<RuntimeConfigBuild> search;
    if (!manual && gather)
        search = [&](bool shared, std::uint32_t shards, const native_capacity::FrontierFloor* single,
                     native_capacity::ScheduleCursor& cursor) {
            return layout(shared, shards, single, &cursor);
        };
    return native_capacity::admit_layout<RuntimeConfigBuild>(
        may_share, may_reuse, make, gather, failed_startup, search);
}

RuntimeConfigBuild build_runtime_config_from_budget(
    std::uint64_t beam,
    std::uint32_t world_size,
    std::uint32_t local_rank,
    std::uint64_t free_before_bytes,
    bool compact_history_storage) {
    return build_runtime_config_from_budget(
        beam,
        world_size,
        local_rank,
        Stream1ModelConfig{},
        free_before_bytes,
        0,
        compact_history_storage);
}

} // namespace beam
