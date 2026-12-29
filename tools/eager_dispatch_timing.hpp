#pragma once

#include "cuda_check.hpp"
#include "../third_party/nlohmann/json.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace beam::calibration {

// One dispatch per observation, independent of the parent workload timed
// by the caller. The existing paired key capture warms the same shapes.
template<class Capture, class Run>
nlohmann::json measure_eager_dispatches(
    const nlohmann::json& manifest, const char* field, unsigned batch, std::size_t repeats,
    cudaStream_t stream, cudaEvent_t begin, cudaEvent_t end, Capture&& capture, Run&& run) {
    using json = nlohmann::json;
    auto result = json::object();
    const auto* comparison = std::getenv("MGB_INFERENCE_COMPARE_COUNTS");
    if (!comparison || !manifest.contains(field)) return result;

    const auto& table = manifest.at(field);
    if (!table.is_object()) throw std::runtime_error("invalid eager dispatch map");
    const auto key = std::to_string(batch);
    if (!table.contains(key)) return result;
    const auto& lengths = table.at(key);
    if (!lengths.is_array()) throw std::runtime_error("invalid eager dispatch list");
    if (lengths.empty()) return result;

    const auto paired = json::parse(comparison).at(key);
    std::set<unsigned> counts;
    for (const auto& n : lengths) {
        if (!n.is_number_unsigned() || n == 0U || n > batch ||
            std::find(paired.begin(), paired.end(), n) == paired.end())
            throw std::runtime_error("invalid or unpaired eager dispatch length");
        counts.insert(n.get<unsigned>());
    }
    capture();
    for (const auto count : counts) {
        auto seconds = json::array();
        for (std::size_t i = 0; i < repeats; ++i) {
            BEAM_CUDA_CHECK(cudaEventRecord(begin, stream));
            run(count);
            BEAM_CUDA_CHECK(cudaEventRecord(end, stream));
            BEAM_CUDA_CHECK(cudaEventSynchronize(end));
            float ms = 0;
            BEAM_CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
            if (!std::isfinite(ms) || ms <= 0)
                throw std::runtime_error("invalid eager dispatch timing");
            seconds.push_back(ms / 1000.0);
        }
        result[std::to_string(count)] = std::move(seconds);
    }
    return result;
}

}  // namespace beam::calibration
