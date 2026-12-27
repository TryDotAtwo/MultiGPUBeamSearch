#include "runtime_config.hpp"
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
    // The production runner already subtracts the measured LibTorch reserve.
    // That executor never uploads native weights or allocates native scratch.
    // Keep the legacy estimate when no explicit Torch reserve is charged.
    if (env_equals("BEAM_STREAM1_EXECUTOR", "libtorch_eager") &&
        (env_present("BEAM_BLEND_DIR") || env_present("BEAM_ENSEMBLE_RESERVE_BYTES"))) {
        return estimate_read_only_table_bytes();
    }
    const std::uint32_t scratch_b_micro = estimate_stream1_scratch_b_micro(config, stream1_model);
    return estimate_read_only_table_bytes() +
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

void set_ring_count_from_logical_shard(RuntimeConfig& config, std::uint32_t stream3_staging_ring_slots) {
    const std::uint64_t local_capacity = local_frontier_capacity(config);
    const std::uint64_t logical_shard_size = ceil_div_u64(local_capacity, config.shard_count);
    // Shard alignment reserves storage. Only real parents can start a
    // transaction. Every rank uses the largest balanced count so the
    // communication schedule is identical even when K is not divisible by W.
    // The pool limit also bounds CUDA graph executables outside the arena.
    const auto limit = env_u32("BEAM_RING_COUNT_LIMIT", 16);
    if (limit == 0U) throw std::invalid_argument("BEAM_RING_COUNT_LIMIT must be nonzero");
    config.ring_count = useful_ring_count(config, logical_shard_size, stream3_staging_ring_slots, limit);
    if (config.ring_count == 0U) {
        throw std::invalid_argument("derived RING_COUNT must be nonzero");
    }
}


// One sweep worth of completed physical-bank jobs. Capacity pressure
// independently forces an exact refresh before another write is admitted.
void set_threshold_period(RuntimeConfig& config) {
    const auto sweep = checked_u32(static_cast<std::uint64_t>(config.shard_count) *
                                   config.shard_buffer_count, "threshold bank count");
    config.global_threshold_update_period_shards =
        env_u32("BEAM_GLOBAL_THRESHOLD_UPDATE_PERIOD_SHARDS", sweep);
}

void set_shard_capacity_from_logical_shard(RuntimeConfig& config) {
    const std::uint64_t logical_shard_size = logical_shard_size_for(config);
    // A round appends the local contribution AND the remote receive slab.
    const std::uint64_t receive_reserve = config.world_size > 1U ? std::max<std::uint64_t>(
        config.stream3_batch_candidates,
        scaled_round_up(config.stream3_batch_candidates, config.stream5_recv_capacity_scale_ppm)) : 0ULL;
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
    const auto last = std::min<std::uint64_t>({limit, UINT32_MAX / banks, remaining / hist});
    if (first > last) return {};
    std::vector<std::uint32_t> shards;
    shards.reserve(last - first + 1ULL);
    for (std::uint32_t s = first; s <= last; ++s) shards.push_back(s);
    return shards;
}

void add_unique_batch(std::vector<std::uint32_t>& batches, std::uint64_t value, std::uint32_t unit) {
    if (value == 0ULL) {
        return;
    }
    const std::uint32_t batch = round_up_u32(value, unit);
    if (std::find(batches.begin(), batches.end(), batch) == batches.end()) {
        batches.push_back(batch);
    }
}

std::vector<std::uint32_t> stream4_batch_candidates(
    const RuntimeConfig& base,
    std::uint64_t logical_shard_size,
    std::uint32_t ring_slot_count,
    std::uint32_t stream4_flow_scale_ppm) {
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

    std::vector<std::uint32_t> batches;
    add_unique_batch(batches, min_batch, base.stream4_batch_alignment);
    for (std::uint32_t div : {1U, 2U, 3U, 4U, 6U, 8U, 12U, 16U, 24U, 32U}) {
        add_unique_batch(batches, ceil_div_u64(logical_shard_size, div), base.stream4_batch_alignment);
    }
    for (std::uint64_t batch = min_batch; batch <= max_batch / 2ULL; batch *= 2ULL) {
        add_unique_batch(batches, batch, base.stream4_batch_alignment);
    }
    std::sort(batches.begin(), batches.end());
    batches.erase(std::remove_if(
        batches.begin(),
        batches.end(),
        [&](std::uint32_t batch) {
            return static_cast<std::uint64_t>(batch) < min_batch ||
                   static_cast<std::uint64_t>(batch) > max_batch;
        }), batches.end());
    return batches;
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
    set_ring_count_from_logical_shard(config, ring_slot_count);
    set_shard_capacity_from_logical_shard(config);
    set_global_spill_capacity(config);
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
    const std::uint64_t stream4_waves = ceil_div_u64(stream4_jobs, config.stream4_active_sort_slots);
    const std::uint64_t stream4_batch_units =
        ceil_div_u64(stream4_batch, config.stream3_batch_candidates);
    const std::uint64_t stream4_sort_work =
        estimated_sort_work_units(stream4_input, config.stream4_batch_candidates);
    const std::uint64_t job_balance =
        stream4_jobs_per_shard > target_stream4_jobs_per_shard
            ? stream4_jobs_per_shard - target_stream4_jobs_per_shard
            : target_stream4_jobs_per_shard - stream4_jobs_per_shard;
    const std::uint64_t target_shards =
        std::max<std::uint64_t>(
            config.stream4_active_sort_slots,
            static_cast<std::uint64_t>(target_shards_per_sort_slot) * config.stream4_active_sort_slots);
    const std::uint64_t shard_balance =
        shard_count > target_shards ? shard_count - target_shards : target_shards - shard_count;
    // Cold order within a grid tier. Minimize serialized waves and submissions,
    // then estimated work. Only equal-work schedules consult locality goals.
    const ScheduleOrder score{stream4_waves, stream4_jobs, stream3_jobs,
                              stream4_sort_work, stream3_sort_work, stream4_batch_units,
                              job_balance, shard_balance, config.ring_count};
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
    out.stream4_waves_per_depth = stream4_waves;
    out.stream4_sort_work_units = stream4_sort_work;
    out.score = score;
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
        set_ring_count_from_logical_shard(build.config, build.stream3_ring_slots);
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

RuntimeConfigBuild build_runtime_config_from_budget(
    std::uint64_t beam,
    std::uint32_t world_size,
    std::uint32_t local_rank,
    const Stream1ModelConfig& stream1_model,
    std::uint64_t free_before_bytes,
    std::uint64_t stream3_resident_candidates,
    bool compact_history_storage) {
    RuntimeConfigBuild build;
    RuntimeConfig& config = build.config;
    config.user_global_beam_width = beam;
    config.world_size = world_size;
    config.local_rank = local_rank;
    config.compact_history_storage = compact_history_storage && world_size > 1U;
    const std::uint32_t stream1_row_budget = env_u32("BEAM_B_MICRO", 8192);
    config.b_micro = stream1_parent_batch_from_row_budget(stream1_row_budget, stream1_model);
    config.stream4_batch_alignment =
        env_present("BEAM_STREAM4_BATCH_ALIGNMENT")
            ? env_u32("BEAM_STREAM4_BATCH_ALIGNMENT", 1024)
            : env_u32("BEAM_STREAM4_BATCH_CANDIDATES_PER_SHARD_UNIT", 1024);
    config.stream4_active_sort_slots = env_u32("BEAM_STREAM4_ACTIVE_SORT_SLOTS", 4);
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
    config.stream5_shared_slot = world_size > 1 && shared;
    const auto compact_wire = env_u32("BEAM_STREAM5_COMPACT_WIRE", 0);
    if (compact_wire > 1U) throw std::invalid_argument("BEAM_STREAM5_COMPACT_WIRE must be 0 or 1");
    config.stream5_compact_wire = world_size > 1 && compact_wire;
    config.stream5_recv_capacity_scale_ppm = env_u32("BEAM_STREAM5_RECV_CAPACITY_SCALE_PPM",
        config.stream5_shared_slot ? 1'000'000 : 2'000'000);
    config.final_materialize_chunk_candidates = env_u32("BEAM_FINAL_MATERIALIZE_CHUNK_CANDIDATES", 0);
    config.single_frontier = env_u32("BEAM_SINGLE_FRONTIER", 0U) != 0U;
    const auto reuse_banks = env_u32("BEAM_REUSE_RETIRED_SURVIVORS", 1U);
    if (reuse_banks > 1U) throw std::invalid_argument("BEAM_REUSE_RETIRED_SURVIVORS must be 0 or 1");
    config.reuse_retired_survivors = reuse_banks != 0U;
    const std::uint32_t default_final_exchange_scale_ppm =
        world_size > UINT32_MAX / 1'000'000U ? UINT32_MAX : world_size * 1'000'000U;
    config.final_materialize_exchange_scale_ppm =
        env_u32("BEAM_FINAL_MATERIALIZE_EXCHANGE_SCALE_PPM", default_final_exchange_scale_ppm);
    config.solved_result_capacity = env_u32("BEAM_SOLVED_RESULT_CAPACITY", 1024);
    config.solve_bucket_gather_scratch_bytes =
        env_u64("BEAM_SOLVE_BUCKET_GATHER_SCRATCH_BYTES", 0);
    // A cold layout is provisional until loaded. The session feeds back the
    // largest observed startup cost outside static storage and the model.
    // An explicitly requested reserve also applies to single-shot launches.
    build.gpu_headroom_bytes = env_u64("BEAM_GPU_HEADROOM_BYTES", 0ULL);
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
        env_u32("BEAM_TARGET_STREAM4_JOBS_PER_SHARD", 4);
    const std::uint32_t target_shards_per_sort_slot =
        env_u32("BEAM_TARGET_SHARDS_PER_SORT_SLOT", 4);
    // Balanced unfiltered flow is the aggregate generated mass divided by
    // ranks. It is a cold estimate, never a bound on a skewed receiver.
    const std::uint32_t stream4_flow_scale_ppm =
        env_u32("BEAM_STREAM4_FLOW_SCALE_PPM", 1'000'000);
    if (min_stream4_jobs_per_shard == 0U || target_stream4_jobs_per_shard == 0U ||
        target_shards_per_sort_slot == 0U || stream4_flow_scale_ppm == 0U) {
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

    RuntimeConfigCandidate best;
    RuntimeConfigCandidate preferred;
    const auto order = [&](const RuntimeConfigCandidate& c) {
        return std::make_pair(c.ring_slot_count < build.resident_staging_slots, c.score);
    };
    bool found = false, have_preference = false;
    const std::uint32_t requested_sort_slots = config.stream4_active_sort_slots;
    for (std::uint32_t sort_slots = requested_sort_slots; sort_slots >= 1U;) {
        RuntimeConfig base = config;
        base.stream4_active_sort_slots = sort_slots;
        for (std::uint32_t shard_count : shard_count_candidates(base, build.gpu_budget_bytes)) {
            // Each shard contributes at least one job, including partial
            // shards. Larger counts cannot beat either incumbent once both
            // have full grids and strictly fewer total jobs.
            if (found && have_preference &&
                best.ring_slot_count >= build.resident_staging_slots &&
                preferred.ring_slot_count >= build.resident_staging_slots &&
                shard_count > std::max(best.stream4_jobs_per_depth, preferred.stream4_jobs_per_depth))
                break;
            base.shard_count = shard_count;
            const std::uint64_t local_capacity = local_frontier_capacity(base);
            const std::uint64_t logical_shard = ceil_div_u64(local_capacity, shard_count);
            for (std::uint32_t ring_slot_count : ring_slots_options) {
                // With shard/ring geometry fixed, a larger trigger affects
                // static storage only if it changes the physical slab.
                std::uint32_t rejected_capacity = 0;
                for (std::uint32_t batch : stream4_batch_candidates(base, logical_shard, ring_slot_count, stream4_flow_scale_ppm)) {
                    RuntimeConfigCandidate candidate;
                    if (!try_make_candidate(
                            base,
                            shard_count,
                            batch,
                            ring_slot_count,
                            min_stream4_jobs_per_shard,
                            target_stream4_jobs_per_shard,
                            target_shards_per_sort_slot,
                            stream4_flow_scale_ppm,
                            candidate)) {
                        continue;
                    }
                    // Track the very same ordinary scheduler before VRAM filtering.
                    // This also distinguishes batching (jobs per ring) from
                    // independent Stream1 lanes and overlapping physical rings.
                    if (sort_slots == requested_sort_slots &&
                        (!have_preference || order(candidate) < order(preferred))) {
                        preferred = candidate;
                        have_preference = true;
                    }
                    if (found && order(candidate) > order(best)) continue;
                    const auto slab = candidate.config.shard_capacity_candidates;
                    if (slab == rejected_capacity) continue;
                    // These allocations coexist during expansion. No device
                    // query can make a plan smaller than this named subset.
                    const auto per_rank = ceil_div_u64(beam, world_size);
                    const auto banks = static_cast<std::uint64_t>(shard_count) * config.shard_buffer_count;
                    const auto bytes_per_bank = static_cast<std::uint64_t>(slab) * sizeof(CandidateMeta)
                        + 2ULL * sizeof(std::uint32_t) * SCORE_BIN_COUNT;
                    if (per_rank > build.gpu_budget_bytes / sizeof(State128) ||
                        banks > (build.gpu_budget_bytes - per_rank * sizeof(State128)) / bytes_per_bank) {
                        rejected_capacity = slab;
                        continue;
                    }
                    candidate.plan = make_static_memory_plan(candidate.config);
                    const auto arena = static_cast<std::uint64_t>(candidate.plan.total_device_bytes);
                    if (arena > build.gpu_budget_bytes ||
                        build.estimated_non_static_device_bytes > build.gpu_budget_bytes - arena) {
                        rejected_capacity = slab;
                        continue;
                    }
                    candidate.estimated_required_device_bytes = arena + build.estimated_non_static_device_bytes;
                    if (!found || order(candidate) < order(best) ||
                        (order(candidate) == order(best) &&
                         candidate.estimated_required_device_bytes < best.estimated_required_device_bytes)) {
                        best = candidate;
                        found = true;
                    }
                }
            }
        }
        if (found || env_present("BEAM_STREAM4_ACTIVE_SORT_SLOTS")) {
            break;
        }
        if (sort_slots == 1U) {
            break;
        }
        --sort_slots;
    }

    if (!found) {
        throw std::runtime_error(
            "no runtime config fits GPU/final-layout budget: budget=" +
            std::to_string(build.gpu_budget_bytes) +
            " free_before=" + std::to_string(free_before_bytes) +
            " headroom=" + std::to_string(build.gpu_headroom_bytes));
    }
    build.preferred_sort_slots = requested_sort_slots;
    build.preferred_ring_count = have_preference ? preferred.config.ring_count : best.config.ring_count;
    build.preferred_staging_slots = have_preference ? preferred.ring_slot_count : best.ring_slot_count;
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
