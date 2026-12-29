#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace beam::calibration {

// Reference the very same FP32 logits as the selected executor. Inspect
// values before saturation and compare exact int32 keys after the ring copy.
// Ties go to even independently of the host's current rounding mode.
inline void check_quantization(const float* scores, const std::int32_t* keys, std::size_t n,
                               float upper, float scale) {
    for (std::size_t i = 0; i < n; ++i) {
        const float x = scores[i];
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite probe logits");
        const float y = std::clamp(x, 0.f, upper) * scale;
        auto expected = static_cast<std::int32_t>(y);
        const auto tail = y - static_cast<float>(expected);
        if (tail > .5f || (tail == .5f && (expected & 1))) ++expected;
        if (keys[i] != expected) throw std::runtime_error("probe integer key disagrees with scorer logits");
    }
}

// A graph replay or layout change is an implementation of the same
// scoring function. One changed key can reverse the last cutoff seat.
template<class Tensor>
void require_same_keys(const Tensor& first_cpu, const Tensor& actual) {
    if (!first_cpu.equal(actual.cpu()))
        throw std::runtime_error("scorer keys changed on the same input");
}

} // namespace beam::calibration
