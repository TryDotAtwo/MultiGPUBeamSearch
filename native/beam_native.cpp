#include "engine_control.hpp"
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <thread>

int run_production_runner(int, char**);
void beam_engine_layout(beam_layout_v1&);
namespace {
std::atomic<bool> occupied{false};
thread_local beam::native::Control* active_control = nullptr;
thread_local const beam_history_api_v1* coarse_history = nullptr;
thread_local const beam_history_api_v2* coarse_history_v2 = nullptr;
thread_local const beam_depth_control_api_v1* active_depth_control_v1 = nullptr;
thread_local const beam_depth_control_api_v1* coarse_depth_control_v1 = nullptr;
thread_local const beam_depth_control_api_v2* active_depth_control_v2 = nullptr;
thread_local const beam_depth_control_api_v2* coarse_depth_control_v2 = nullptr;
bool valid_history(const beam_history_api_v1* api) {
    return api && api->abi_version == BEAM_NATIVE_ABI_VERSION &&
        api->struct_size >= sizeof(*api) && api->user_data && api->initialize &&
        api->write && api->read && api->stats && api->close && api->error;
}
bool valid_history_v2(const beam_history_api_v2* api) {
    return api && api->abi_version == 2U && api->struct_size >= sizeof(*api) &&
        valid_history(&api->base) && api->initialize_compact && api->write_compact;
}
bool valid_depth_control(const beam_depth_control_api_v1* api) {
    return api && api->abi_version == BEAM_NATIVE_ABI_VERSION &&
        api->struct_size >= sizeof(*api) && api->user_data && api->decide && api->error;
}
bool valid_depth_control_v2(const beam_depth_control_api_v2* api) {
    return api && api->abi_version == 2U && api->struct_size >= sizeof(*api) &&
        api->user_data && api->decide && api->error;
}
std::vector<std::string> copy_arguments(int argc, const char* const* argv) {
    if(argc < 1 || argc > 4096 || !argv) throw std::invalid_argument("invalid native argv");
    std::vector<std::string> args;
    args.reserve(argc);
    for(int i=0; i<argc; ++i) {
        if(!argv[i]) throw std::invalid_argument("null native argument");
        args.emplace_back(argv[i]);
    }
    return args;
}
std::vector<char*> argument_views(std::vector<std::string>& args) {
    std::vector<char*> views;
    for(auto& arg : args) views.push_back(arg.data());
    views.push_back(nullptr);
    return views;
}
}
struct beam_context {
    beam::native::Control control;
    std::vector<std::string> args;
    std::thread worker;
};
beam::native::Control* beam::native::current_control() noexcept { return active_control; }
const beam_history_api_v1* beam::native::current_history() noexcept {
    return active_control ? &active_control->history.base : coarse_history;
}
const beam_history_api_v2* beam::native::current_history_v2() noexcept {
    if (!active_control) return coarse_history_v2;
    const auto& api = active_control->history;
    return api.abi_version == 2U ? &api : nullptr;
}
const beam_depth_control_api_v1* beam::native::current_depth_control_v1() noexcept {
    if (active_depth_control_v1) return active_depth_control_v1;
    if (active_control && active_control->depth_control_v1.user_data) {
        return &active_control->depth_control_v1;
    }
    return coarse_depth_control_v1;
}
const beam_depth_control_api_v2* beam::native::current_depth_control_v2() noexcept {
    if (active_depth_control_v2) return active_depth_control_v2;
    if (active_control && active_control->depth_control_v2.user_data) {
        return &active_control->depth_control_v2;
    }
    return coarse_depth_control_v2;
}

extern "C" {
uint32_t beam_native_abi_version() { return BEAM_NATIVE_ABI_VERSION; }
beam_result beam_native_layout(beam_layout_v1* layout) {
    if(!layout || layout->abi_version != BEAM_NATIVE_ABI_VERSION ||
       layout->struct_size < sizeof(*layout)) return BEAM_INVALID;
    try { beam_engine_layout(*layout); return BEAM_OK; }
    catch(...) { return BEAM_FAILED; }
}
beam_result beam_context_create(uint32_t version, beam_context** out) {
    if(!out) return BEAM_INVALID;
    *out = nullptr;
    if(version != BEAM_NATIVE_ABI_VERSION) return BEAM_INVALID;
    if(occupied.exchange(true)) return BEAM_BUSY;
    try { *out = new beam_context; return BEAM_OK; }
    catch(...) { occupied = false; return BEAM_FAILED; }
}
beam_result beam_context_set_graph_hash(beam_context* ctx, const char* hash, uint64_t length) {
    if(!ctx || !hash || length != 64) return BEAM_INVALID;
    try {
        for(uint64_t i = 0; i < length; ++i)
            if(!((hash[i] >= '0' && hash[i] <= '9') || (hash[i] >= 'a' && hash[i] <= 'f')))
                return BEAM_INVALID;
        std::lock_guard lock(ctx->control.mutex);
        if(ctx->control.phase != BEAM_CREATED) return BEAM_BUSY;
        ctx->control.expected_graph_hash.assign(hash, static_cast<std::size_t>(length));
        return BEAM_OK;
    } catch(...) { return BEAM_FAILED; }
}
beam_result beam_context_prepare(beam_context* ctx, int argc, const char* const* argv) {
    if(!ctx) return BEAM_INVALID;
    try {
        auto args = copy_arguments(argc, argv);
        std::lock_guard lock(ctx->control.mutex);
        if(ctx->control.phase != BEAM_CREATED) return BEAM_BUSY;
        ctx->args = std::move(args);
        ctx->control.phase = BEAM_PREPARING;
        ctx->worker = std::thread([ctx] {
            active_control = &ctx->control;
            active_depth_control_v1 = ctx->control.depth_control_v1.user_data
                ? &ctx->control.depth_control_v1
                : nullptr;
            active_depth_control_v2 = ctx->control.depth_control_v2.user_data
                ? &ctx->control.depth_control_v2
                : nullptr;
            try {
                auto argv = argument_views(ctx->args);
                int result = run_production_runner(static_cast<int>(ctx->args.size()), argv.data());
                ctx->control.finish(result == 0 ? BEAM_OK : BEAM_FAILED,
                                    result == 0 ? "" : "native engine returned failure");
            } catch(const beam::native::Cancelled& error) {
                ctx->control.finish(BEAM_CANCELLED, error.what());
            } catch(const std::exception& error) {
                ctx->control.finish(BEAM_FAILED, error.what());
            } catch(...) { ctx->control.finish(BEAM_FAILED, "unknown native exception"); }
            active_depth_control_v1 = nullptr;
            active_depth_control_v2 = nullptr;
            active_control = nullptr;
        });
        return BEAM_OK;
    } catch(const std::invalid_argument&) { return BEAM_INVALID; }
      catch(...) { ctx->control.finish(BEAM_FAILED, "cannot start native worker"); return BEAM_FAILED; }
}
static beam_result set_history(beam_context* ctx, const beam_history_api_v2& api) {
    if(!ctx) return BEAM_INVALID;
    try {
        std::lock_guard lock(ctx->control.mutex);
        if(ctx->control.phase != BEAM_CREATED) return BEAM_BUSY;
        ctx->control.history = api;
        return BEAM_OK;
    } catch(...) { return BEAM_FAILED; }
}
beam_result beam_context_set_history(beam_context* ctx, const beam_history_api_v1* api) {
    if (!valid_history(api)) return BEAM_INVALID;
    beam_history_api_v2 wide{};
    wide.base = *api; // also clear a previous v2 registration
    return set_history(ctx, wide);
}
beam_result beam_context_set_history_v2(beam_context* ctx, const beam_history_api_v2* api) {
    return valid_history_v2(api) ? set_history(ctx, *api) : BEAM_INVALID;
}
beam_result beam_context_set_depth_control(
    beam_context* ctx,
    const beam_depth_control_api_v1* api) {
    if(!ctx || !valid_depth_control(api)) return BEAM_INVALID;
    try {
        std::lock_guard lock(ctx->control.mutex);
        if(ctx->control.phase != BEAM_CREATED) return BEAM_BUSY;
        ctx->control.depth_control_v1 = *api;
        return BEAM_OK;
    } catch(...) { return BEAM_FAILED; }
}
beam_result beam_context_set_depth_control_v2(
    beam_context* ctx,
    const beam_depth_control_api_v2* api) {
    if(!ctx || !valid_depth_control_v2(api)) return BEAM_INVALID;
    try {
        std::lock_guard lock(ctx->control.mutex);
        if(ctx->control.phase != BEAM_CREATED) return BEAM_BUSY;
        ctx->control.depth_control_v2 = *api;
        return BEAM_OK;
    } catch(...) { return BEAM_FAILED; }
}
beam_result beam_context_submit(beam_context* ctx, const beam_job_v1* job) {
    if(!ctx || !job || job->abi_version != BEAM_NATIVE_ABI_VERSION ||
       job->struct_size < sizeof(*job) || !job->state || !job->state_len ||
       job->state_len > 65536 || !job->output_directory || !job->output_directory_len ||
       job->output_directory_len > 32768) return BEAM_INVALID;
    try {
        std::lock_guard lock(ctx->control.mutex);
        auto& control = ctx->control;
        if(control.phase != BEAM_READY || control.stop) return BEAM_BUSY;
        if(job->sequence != control.completed) return BEAM_INVALID;
        std::string directory(job->output_directory, job->output_directory_len);
        if(directory.find('\0') != std::string::npos ||
           !std::filesystem::path(directory).is_absolute() ||
           !std::filesystem::is_directory(directory)) return BEAM_INVALID;
        beam::native::Job copy;
        copy.sequence = job->sequence;
        copy.state.assign(job->state, job->state + job->state_len);
        copy.directory = std::move(directory);
        control.pending = std::move(copy);
        control.has_pending = true;
        control.phase = BEAM_RUNNING;
        control.changed.notify_all();
        return BEAM_OK;
    } catch(...) { return BEAM_FAILED; }
}
beam_result beam_context_wait(beam_context* ctx, uint64_t timeout_ms) {
    if(!ctx || timeout_ms > static_cast<uint64_t>(INT64_MAX)) return BEAM_INVALID;
    try {
        std::unique_lock lock(ctx->control.mutex);
        auto& control = ctx->control;
        if(control.phase == BEAM_CREATED) return BEAM_INVALID;
        if(!control.changed.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
            return control.phase == BEAM_READY || control.phase == BEAM_STOPPED || control.phase == BEAM_ERROR;
        })) return BEAM_TIMEOUT;
        return control.stop ? BEAM_CANCELLED : control.result;
    } catch(...) { return BEAM_FAILED; }
}
beam_result beam_context_status(beam_context* ctx, beam_status_v1* status) {
    if(!ctx || !status || status->abi_version != BEAM_NATIVE_ABI_VERSION ||
       status->struct_size < sizeof(*status)) return BEAM_INVALID;
    try {
        std::lock_guard lock(ctx->control.mutex);
        status->phase = ctx->control.phase;
        status->result = ctx->control.result;
        status->completed_jobs = ctx->control.completed;
        return BEAM_OK;
    } catch(...) { return BEAM_FAILED; }
}
beam_result beam_context_cancel(beam_context* ctx) {
    if(!ctx) return BEAM_INVALID;
    try {
        std::lock_guard lock(ctx->control.mutex);
        ctx->control.stop = true;
        ctx->control.changed.notify_all();
        return BEAM_OK;
    } catch(...) { return BEAM_FAILED; }
}
beam_result beam_context_error(beam_context* ctx, char* dst, uint64_t capacity, uint64_t* required) {
    if(!ctx || !required || (!dst && capacity)) return BEAM_INVALID;
    try {
        std::lock_guard lock(ctx->control.mutex);
        const auto& message = ctx->control.error;
        *required = message.size() + 1;
        if(capacity < *required) return BEAM_BUFFER_TOO_SMALL;
        std::memcpy(dst, message.c_str(), *required);
        return BEAM_OK;
    } catch(...) { return BEAM_FAILED; }
}
beam_result beam_context_destroy(beam_context* ctx) {
    if(!ctx) return BEAM_OK;
    try {
        beam_context_cancel(ctx);
        if(ctx->worker.joinable()) ctx->worker.join();
        delete ctx;
        occupied = false;
        return BEAM_OK;
    } catch(...) { return BEAM_FAILED; }
}
int beam_native_main_with_history_and_depth_control(
    int argc,
    const char* const* argv,
    const beam_history_api_v1* history,
    const beam_depth_control_api_v1* depth_control) {
    if(history && !valid_history(history)) return 1;
    if(depth_control && !valid_depth_control(depth_control)) return 1;
    if(occupied.exchange(true)) return 1;
    coarse_history=history;
    coarse_depth_control_v1=depth_control;
    coarse_depth_control_v2=nullptr;
    int result = 1;
    try {
        auto args = copy_arguments(argc, argv);
        auto views = argument_views(args);
        result = run_production_runner(argc, views.data());
    } catch(const std::exception& error) {
        std::cerr << "production_runner_error=" << error.what() << '\n';
    } catch(...) { std::cerr << "production_runner_error=unknown exception\n"; }
    coarse_history=nullptr;
    coarse_depth_control_v1=nullptr;
    coarse_depth_control_v2=nullptr;
    occupied = false;
    return result;
}
static int run_with_depth_control_v2(
    int argc,
    const char* const* argv,
    const beam_history_api_v1* history,
    const beam_history_api_v2* compact,
    const beam_depth_control_api_v2* depth_control) {
    if(history && !valid_history(history)) return 1;
    if(depth_control && !valid_depth_control_v2(depth_control)) return 1;
    if(occupied.exchange(true)) return 1;
    coarse_history=history;
    coarse_history_v2=compact;
    coarse_depth_control_v1=nullptr;
    coarse_depth_control_v2=depth_control;
    int result = 1;
    try {
        auto args = copy_arguments(argc, argv);
        auto views = argument_views(args);
        result = run_production_runner(argc, views.data());
    } catch(const std::exception& error) {
        std::cerr << "production_runner_error=" << error.what() << '\n';
    } catch(...) { std::cerr << "production_runner_error=unknown exception\n"; }
    coarse_history=nullptr;
    coarse_history_v2=nullptr;
    coarse_depth_control_v1=nullptr;
    coarse_depth_control_v2=nullptr;
    occupied = false;
    return result;
}
int beam_native_main_with_history_and_depth_control_v2(
    int argc, const char* const* argv, const beam_history_api_v1* history,
    const beam_depth_control_api_v2* depth_control) {
    return run_with_depth_control_v2(argc, argv, history, nullptr, depth_control);
}
int beam_native_main_with_history_v2_and_depth_control_v2(
    int argc, const char* const* argv, const beam_history_api_v2* history,
    const beam_depth_control_api_v2* depth_control) {
    if (!valid_history_v2(history)) return 1;
    return run_with_depth_control_v2(argc, argv, &history->base, history, depth_control);
}
int beam_native_main_with_history(int argc, const char* const* argv, const beam_history_api_v1* history) {
    return beam_native_main_with_history_and_depth_control(argc, argv, history, nullptr);
}
int beam_native_main(int argc, const char* const* argv) {
    return beam_native_main_with_history(argc,argv,nullptr);
}
}
